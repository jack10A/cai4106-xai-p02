"""Temporary, single-layer ROME-style GPT-2 edits for the live GUI.

The optimisation settings below mirror ``final.ipynb`` (edit sweep cell) so the
live tool and the saved notebook sweep are the same experiment on one prompt:
25 Adam steps, learning rate 0.05, KL locality weight 0.05 over up to six
dataset control prompts, L2 weight 1e-4, and a ridge-regularised ``C^-1 k`` key
direction (10% of the mean key energy) estimated from the dataset's subject keys.
Differences that remain are reported in the response under ``settings``.
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from p02_tracing_core import MODEL_RUN_LOCK, get_model

EDIT_STEPS = 25          # notebook ROME_STEPS
EDIT_LR = 0.05           # notebook ROME_LR
KL_WEIGHT = 0.05         # notebook ROME_KL_WEIGHT
DELTA_WEIGHT = 1e-4      # notebook ROME_DELTA_WEIGHT
MAX_KL_CONTROLS = 6      # notebook ROME_MAX_LOCALITY_PROMPTS
RIDGE_FRACTION = 0.1     # notebook: ridge = 10% of mean key energy


def run_edit(req):
    with MODEL_RUN_LOCK, torch.enable_grad():
        bridge, device, _, layers = get_model(req.model_name)
        if req.layer >= layers:
            raise ValueError(f"Choose a layer from 0 to {layers - 1}.")
        hf = bridge.original_model
        projection = hf.transformer.h[req.layer].mlp.c_proj
        weight = projection.weight
        answers = [bridge.tokenizer.encode(s, add_special_tokens=False)
                   for s in (req.target, req.new_target)]
        if any(len(ids) != 1 for ids in answers) or answers[0] == answers[1]:
            raise ValueError("Use two different single-token answers, including their leading spaces.")
        if not all(s.strip() for s in (req.subject, req.continuation, req.control)):
            raise ValueError("Enter a subject, continuation and control prompt.")
        prompt = req.subject + req.continuation
        if prompt.strip() == req.control.strip():
            raise ValueError("Choose a different control prompt.")
        old, new = [ids[0] for ids in answers]

        def tokens(text):
            ids = bridge.to_tokens(text).to(device)
            if ids.shape[1] > hf.config.n_positions:
                raise ValueError("Prompt exceeds the model context length.")
            return ids

        def logits(ids):
            return hf(input_ids=ids, use_cache=False).logits[0, -1].float()

        def subject_key(subject, phrase):
            ids, prefix = tokens(phrase), tokens(subject)
            if not torch.equal(ids[:, :prefix.shape[1]], prefix):
                raise ValueError("The subject must end on a token boundary. Start the continuation with a space.")
            keys = []
            def capture(module, args):
                keys.append(args[0][0, prefix.shape[1]-1].detach().float().clone())
            hook = projection.register_forward_pre_hook(capture)
            try:
                with torch.no_grad():
                    base = logits(ids)
            finally:
                hook.remove()
            return keys[0], base, ids, prefix.shape[1]-1

        key, before, ids, position = subject_key(req.subject, prompt)
        control = tokens(req.control)
        with torch.no_grad():
            control_before = logits(control).log_softmax(-1)

        examples = json.loads((Path(__file__).resolve().parents[2] / "dataset.json").read_text(encoding="utf-8-sig"))
        references = [r for r in examples if r["subject"] != req.subject]
        # Reference rows whose subject does not end on a token boundary are
        # skipped rather than failing the user's edit with a confusing error.
        bank_keys, kl_controls = [], []
        for r in references:
            try:
                k, base_logits, r_ids, r_pos = subject_key(r["subject"], r["subject"] + r["continuation"])
            except ValueError:
                continue
            bank_keys.append(k)
            if len(kl_controls) < MAX_KL_CONTROLS:
                kl_controls.append((r_ids, r_pos, base_logits.log_softmax(-1)))
        if not bank_keys:
            raise ValueError("No usable reference prompts were found in dataset.json.")
        bank = torch.stack(bank_keys)
        ridge = bank.square().mean().clamp_min(1e-6) * RIDGE_FRACTION
        gram = bank @ bank.T + len(bank) * ridge * torch.eye(len(bank), device=device)
        direction = key - bank.T @ torch.linalg.solve(gram, bank @ key)   # proportional to C^-1 k
        direction = direction / torch.dot(key, direction).clamp_min(1e-12)

        delta = torch.zeros(weight.shape[1], device=device, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=EDIT_LR)

        def injector(pos):
            def inject(module, args, output):
                patched = output.clone()
                patched[:, pos] += delta.to(output.dtype)
                return patched
            return inject

        for _ in range(EDIT_STEPS):
            optimizer.zero_grad(set_to_none=True)
            hook = projection.register_forward_hook(injector(position))
            try:
                target_loss = -logits(ids).log_softmax(-1)[new]
            finally:
                hook.remove()
            kl = torch.zeros((), device=device)
            for c_ids, c_pos, c_base_logp in kl_controls:
                hook = projection.register_forward_hook(injector(c_pos))
                try:
                    new_logp = logits(c_ids).log_softmax(-1)
                finally:
                    hook.remove()
                kl = kl + torch.sum(c_base_logp.exp() * (c_base_logp - new_logp))
            if kl_controls:
                kl = kl / len(kl_controls)
            loss = target_loss + KL_WEIGHT * kl + DELTA_WEIGHT * delta.square().sum()
            delta.grad, = torch.autograd.grad(loss, delta)
            optimizer.step()

        with torch.no_grad():
            original = weight.clone()
            try:
                weight.add_(torch.outer(direction, delta.detach()).to(weight.dtype))
                after = logits(ids).softmax(-1)
                locality = F.kl_div(logits(control).log_softmax(-1), control_before.exp(), reduction="sum")
                measurements = [before.softmax(-1)[old], after[old], before.softmax(-1)[new], after[new], locality]
                if not torch.stack(measurements).isfinite().all():
                    raise RuntimeError("The edit produced non-finite measurements.")
            finally:
                weight.copy_(original)
        result = dict(zip(("old_before", "old_after", "new_before", "new_after", "locality_kl"),
                          map(float, measurements)), model=req.model_name, layer=req.layer,
                      prompt=prompt, target=req.target, new_target=req.new_target, control=req.control)
        result["settings"] = {
            "steps": EDIT_STEPS, "lr": EDIT_LR, "kl_weight": KL_WEIGHT,
            "delta_weight": DELTA_WEIGHT, "kl_control_prompts": len(kl_controls),
            "key_bank_size": len(bank_keys),
            "same_optimizer_settings_as_notebook": True,
            "note": ("Same optimiser settings as the notebook edit sweep, applied to this one prompt. "
                     "The notebook sweep uses a different edit subject, controls and covariance prompts "
                     "(its own dataset rows), so its numbers are not interchangeable with this result."),
        }
        return result
