"""Core causal-tracing logic for P02 medical fact localization.

Shared by the Streamlit app and the FastAPI backend.

Implements the ROME-style causal trace:
  * corrupt the subject-token embeddings with Gaussian noise;
  * restore clean activations for a window of layers around each centre layer,
    one token position at a time;
  * read out the probability of the correct target token at the final position.

The subject-swap control replaces the subject with a same-category, same
tokenized-length subject and performs the same restoration.

Two extra diagnostics are exposed:
  * ``grids`` are averaged over the requested seeds (seed variability);
  * ``reference`` restores clean activations at *every* layer and position and
    checks that the target probability returns to ``p_clean`` (restoration
    fraction ~1.0). This is the sanity check from the Week-1 checklist.
"""

from __future__ import annotations

import gc
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformer_lens import TransformerBridge  # type: ignore

COMPS = ["hook_resid_pre", "hook_mlp_out", "hook_attn_out"]
DEFAULT_NOISE_MULT = 3.0
DEFAULT_WINDOW = 2
DEFAULT_SEED = 0
MAX_SEEDS = 5

_model = None
_device = None
_embed_std = None
_n_layers = None
_model_name = None
MODEL_NAMES = ("gpt2-medium", "gpt2-large")
MODEL_RUN_LOCK = threading.RLock()


def get_model(model_name: str = "gpt2-medium"):
    """Load the selected supported GPT-2 model, keeping only one in memory."""
    global _model, _device, _embed_std, _n_layers, _model_name
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model {model_name!r}; choose one of {MODEL_NAMES}.")
    with MODEL_RUN_LOCK:
        if _model is None or _model_name != model_name:
            if _model is not None:
                _model = None
                _model_name = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _device = "cuda" if torch.cuda.is_available() else "cpu"
            env_key = "GPT2_MEDIUM_PATH" if model_name == "gpt2-medium" else "GPT2_LARGE_PATH"
            model_source = os.environ.get(env_key, model_name)
            if model_source != model_name and not os.path.isdir(model_source):
                raise FileNotFoundError(f"{env_key} points to a missing model folder: {model_source}")
            _model = TransformerBridge.boot_transformers(model_source, device=_device)
            _model.enable_compatibility_mode(disable_warnings=True)
            _model.eval()
            _embed_std = float(_model.embed.weight.std().item())
            _n_layers = int(_model.cfg.n_layers)
            _model_name = model_name
    return _model, _device, _embed_std, _n_layers


def model_status():
    return {"available_models": list(MODEL_NAMES), "active_model": _model_name,
            "device": _device or ("cuda" if torch.cuda.is_available() else "cpu")}


def prob(logits: torch.Tensor, tid: int) -> torch.Tensor:
    return torch.softmax(logits[:, -1, :], dim=-1)[:, tid]


def logit_diff(logits: torch.Tensor, tid: int, foil: int) -> torch.Tensor:
    """Final-position logit(target) - logit(foil); supports batches."""
    last = logits[:, -1, :]
    return last[:, tid] - last[:, foil]


def normalise_recovery(grid: np.ndarray, base: float, clean: float) -> np.ndarray:
    """(restored - corrupted) / (clean - corrupted); 1.0 = full restoration.

    Unlike probability, a logit difference is unbounded, so recovery is shown
    as a fraction of the clean-minus-corrupted gap. Values can be negative or
    exceed one. A (near) zero gap gives zeros rather than dividing by it.
    """
    denom = float(clean) - float(base)
    if abs(denom) < 1e-6:
        return np.zeros_like(grid, dtype=np.float32)
    return ((grid - float(base)) / denom).astype(np.float32)


def resolve_foil(model, swap_tokens: torch.Tensor, tid: int, foil: Optional[str]) -> Tuple[int, bool]:
    """Foil token for the logit difference.

    Explicit ``foil`` must be a single token different from the target. If
    omitted, use the strongest non-target prediction on the swap prompt, which
    is deterministic and independent of the noise seed. Returns (id, auto).
    """
    if foil is not None and foil.strip():
        fid = encode_target(model, foil)
        if fid == tid:
            raise ValueError("The foil token must differ from the target token.")
        return fid, False
    with torch.inference_mode():
        logits = model(swap_tokens.to(next(model.parameters()).device))[0, -1].float().clone()
        logits[tid] = float("-inf")
        return int(torch.argmax(logits).item()), True


def clean_top1_info(model, tokens: torch.Tensor, tid: int) -> Dict[str, Any]:
    """Is the target the model's top-1 prediction on the clean prompt?"""
    with torch.inference_mode():
        probs = torch.softmax(model(tokens)[0, -1].float(), dim=-1)
    top = int(torch.argmax(probs).item())
    rank = int((probs > probs[tid]).sum().item()) + 1
    return {
        "top1_token": model.tokenizer.decode([top]),
        "top1_p": float(probs[top].item()),
        "target_rank": rank,
        "target_p": float(probs[tid].item()),
        "is_top1": bool(top == tid),
    }


def token_labels(model, prompt: str) -> List[str]:
    toks = model.to_str_tokens(prompt)
    # TransformerLens may include BOS-like token label; keep as-is for alignment.
    return [str(t) for t in toks]


def token_count(model, text: str) -> int:
    return int(model.to_tokens(text).shape[1])


def encode_target(model, target: str) -> int:
    ids = model.tokenizer.encode(target, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"Target must encode as exactly one token; got {len(ids)}. "
            "Choose a single-token answer, including its leading space."
        )
    return int(ids[0])


def _reference_restore_all(model, run_tokens, cache, tid: int, L: int, add_noise=None) -> float:
    """Restore clean activations at every layer/component/position and read out p.

    If restoration is implemented correctly, this run is equivalent to the clean
    prompt, so the target probability should match ``p_clean`` (abs diff ~0).
    """
    hooks = []
    if add_noise is not None:
        hooks.append(("hook_embed", add_noise))
    for l in range(L):
        for comp in COMPS:
            name = f"blocks.{l}.{comp}"

            def restore_all(act, hook, _n=name):
                act = act.clone()
                act[:] = cache[_n]
                return act

            hooks.append((name, restore_all))
    return float(prob(model.run_with_hooks(run_tokens, fwd_hooks=hooks), tid).item())


@torch.inference_mode()
def trace(
    prompt: str,
    subj_end: int,
    tid: int,
    seed: int,
    noise_mult: float,
    window: int,
    model_name: str = "gpt2-medium",
    with_ablation: bool = False,
    foil: Optional[int] = None,
):
    """Gaussian-noise causal tracing for a single prompt and seed.

    Returns
    -------
    p_clean, p_corrupt, grids, p_restore_all, ablation, knockout, ld
        ``ld`` is ``None`` unless a ``foil`` token id is given; then it holds the
        raw logit-difference ``clean``/``corrupt`` values and ``grids`` (same
        shape as the probability grids) from the same forward passes.
        ``grids[component]`` has shape ``[L, T]``. ``p_restore_all`` is the
        reference check (restore all -> should equal ``p_clean``). ``ablation``
        (only when ``with_ablation``) holds paired-ablation necessity curves:
        for each component and layer, the target probability when the *clean*
        activation at the subject positions (or the final position) is replaced
        by its corrupted counterpart — the inverse question of restoration.
        ``knockout`` blocks subject->final attention transfer at one layer at a
        time (pre-softmax scores set to -1e9, so the remaining keys
        renormalise), testing dependence on that attention path. This does not
        uniquely distinguish factual storage from information transport.
    """
    model, device, embed_std, L = get_model(model_name)
    tokens = model.to_tokens(prompt).to(device)
    T = int(tokens.shape[1])
    gen = torch.Generator().manual_seed(int(seed))
    noise = (
        torch.randn(1, max(subj_end - 1, 0), model.cfg.d_model, generator=gen)
        .to(device)
        .to(torch.float32)
        * (float(noise_mult) * embed_std)
    )

    def add_noise(act, hook):
        act = act.clone()
        if subj_end > 1:
            act[:, 1:subj_end, :] = act[:, 1:subj_end, :] + noise
        return act

    comp_names = [f"blocks.{l}.{c}" for l in range(L) for c in COMPS]
    clean_logits, cache = model.run_with_cache(tokens, names_filter=comp_names)
    p_clean = float(prob(clean_logits, tid).item())
    corrupt_logits = model.run_with_hooks(tokens, fwd_hooks=[("hook_embed", add_noise)])
    p_corrupt = float(prob(corrupt_logits, tid).item())
    ld: Optional[Dict[str, Any]] = None
    if foil is not None:
        ld = {
            "clean": float(logit_diff(clean_logits, tid, foil).item()),
            "corrupt": float(logit_diff(corrupt_logits, tid, foil).item()),
            "grids": {},
        }

    ar = torch.arange(T, device=device)
    batch = tokens.repeat(T, 1)
    grids: Dict[str, np.ndarray] = {}
    for comp in COMPS:
        grid = np.zeros((L, T), dtype=np.float32)
        ld_grid = np.zeros((L, T), dtype=np.float32) if foil is not None else None
        for l in range(L):
            lo, hi = max(0, l - window), min(L, l + window + 1)
            hooks = [("hook_embed", add_noise)]
            for wl in range(lo, hi):
                name = f"blocks.{wl}.{comp}"

                def restore(act, hook, _n=name):
                    act = act.clone()
                    act[ar, ar, :] = cache[_n][0, ar, :]
                    return act

                hooks.append((name, restore))
            out = model.run_with_hooks(batch, fwd_hooks=hooks)
            grid[l] = prob(out, tid).detach().cpu().numpy()
            if ld_grid is not None:
                ld_grid[l] = logit_diff(out, tid, foil).detach().cpu().numpy()
        grids[comp] = grid
        if ld is not None:
            ld["grids"][comp] = ld_grid

    p_restore_all = _reference_restore_all(model, tokens, cache, tid, L, add_noise)

    ablation = None
    knockout: Optional[List[float]] = None
    if with_ablation:
        with model.hooks(fwd_hooks=[("hook_embed", add_noise)]):
            _, corrupt_cache = model.run_with_cache(tokens, names_filter=comp_names)
        groups = {
            "subject": torch.arange(1, max(subj_end, 1), device=device),
            "final": torch.tensor([T - 1], device=device),
        }
        ablation = {}
        for comp in COMPS:
            curves: Dict[str, List[float]] = {}
            for group, idxs in groups.items():
                vals: List[float] = []
                for l in range(L):
                    name = f"blocks.{l}.{comp}"

                    def ablate(act, hook, _n=name, _i=idxs):
                        act = act.clone()
                        act[:, _i, :] = corrupt_cache[_n][:, _i, :]
                        return act

                    p = prob(model.run_with_hooks(tokens, fwd_hooks=[(name, ablate)]), tid)
                    vals.append(float(p.item()))
                curves[group] = vals
            ablation[comp] = curves

        # Attention knockout: cut the subject -> final-token attention pathway
        # at one layer at a time. Compare dependence on this path with paired
        # ablation, without treating either test as a unique storage diagnostic.
        subj_cols = slice(1, max(subj_end, 1))
        knockout: List[float] = []
        for l in range(L):
            score_name = f"blocks.{l}.attn.hook_attn_scores"

            def knock_out(act, hook, _n=score_name):
                act = act.clone()
                act[:, :, T - 1, subj_cols] = -1e9
                return act

            p = prob(model.run_with_hooks(tokens, fwd_hooks=[(score_name, knock_out)]), tid)
            knockout.append(float(p.item()))

    return p_clean, p_corrupt, grids, p_restore_all, ablation, knockout, ld


@torch.inference_mode()
def trace_swap(
    prompt: str,
    swap_prompt: str,
    tid: int,
    window: int,
    model_name: str = "gpt2-medium",
    foil: Optional[int] = None,
):
    """Subject-swap causal tracing for a single prompt.

    Returns
    -------
    p_clean, p_swap, grids, p_restore_all, ld
        ``p_restore_all`` restores clean activations into the swap run at every
        layer/position, so it should equal ``p_clean``. ``ld`` is ``None``
        unless a ``foil`` id is given (see :func:`trace`).
    """
    model, device, _, L = get_model(model_name)
    tokens = model.to_tokens(prompt).to(device)
    sw_tokens = model.to_tokens(swap_prompt).to(device)
    if tokens.shape != sw_tokens.shape:
        raise ValueError(
            f"Swap prompt token length mismatch: subject prompt has {tokens.shape[1]} tokens, "
            f"swap prompt has {sw_tokens.shape[1]} tokens. Swap tracing requires equal tokenized length."
        )
    T = int(tokens.shape[1])
    ar = torch.arange(T, device=device)
    batch = sw_tokens.repeat(T, 1)
    clean_logits, cache = model.run_with_cache(
        tokens, names_filter=[f"blocks.{l}.{c}" for l in range(L) for c in COMPS]
    )
    p_clean = float(prob(clean_logits, tid).item())
    swap_logits = model(sw_tokens)
    p_swap = float(prob(swap_logits, tid).item())
    ld: Optional[Dict[str, Any]] = None
    if foil is not None:
        ld = {
            "clean": float(logit_diff(clean_logits, tid, foil).item()),
            "corrupt": float(logit_diff(swap_logits, tid, foil).item()),
            "grids": {},
        }
    grids: Dict[str, np.ndarray] = {}
    for comp in COMPS:
        grid = np.zeros((L, T), dtype=np.float32)
        ld_grid = np.zeros((L, T), dtype=np.float32) if foil is not None else None
        for l in range(L):
            lo, hi = max(0, l - window), min(L, l + window + 1)
            hooks = []
            for wl in range(lo, hi):
                name = f"blocks.{wl}.{comp}"

                def restore(act, hook, _n=name):
                    act = act.clone()
                    act[ar, ar, :] = cache[_n][0, ar, :]
                    return act

                hooks.append((name, restore))
            out = model.run_with_hooks(batch, fwd_hooks=hooks)
            grid[l] = prob(out, tid).detach().cpu().numpy()
            if ld_grid is not None:
                ld_grid[l] = logit_diff(out, tid, foil).detach().cpu().numpy()
        grids[comp] = grid
        if ld is not None:
            ld["grids"][comp] = ld_grid

    p_restore_all = _reference_restore_all(model, sw_tokens, cache, tid, L)
    return p_clean, p_swap, grids, p_restore_all, ld


def _peak_for_grids(grids: Dict[str, np.ndarray], p_corrupt: float, p_clean: float):
    best = None
    for comp, grid in grids.items():
        idx = np.unravel_index(int(np.argmax(grid)), grid.shape)
        layer, pos = int(idx[0]), int(idx[1])
        val = float(grid[layer, pos])
        recovery = val - float(p_corrupt)
        recovery_pct = 0.0
        denom = float(p_clean) - float(p_corrupt)
        if abs(denom) > 1e-12:
            recovery_pct = max(0.0, (val - float(p_corrupt)) / denom * 100.0)
        cand = {
            "component": comp,
            "layer": layer,
            "token_pos": pos,
            "restored_p": val,
            "delta_vs_corrupt": recovery,
            "delta_vs_clean": val - float(p_clean),
            "recovery_pct": recovery_pct,
        }
        if best is None or cand["restored_p"] > best["restored_p"]:
            best = cand
    return best


def peaks_per_component(
    grids: Dict[str, np.ndarray], p_base: float, p_clean: float
) -> Dict[str, Dict[str, Any]]:
    """Best (layer, token) per component — like `_peak_for_grids`, but one
    entry per component instead of only the global winner."""
    out: Dict[str, Dict[str, Any]] = {}
    denom = float(p_clean) - float(p_base)
    for comp, grid in grids.items():
        idx = np.unravel_index(int(np.argmax(grid)), grid.shape)
        layer, pos = int(idx[0]), int(idx[1])
        val = float(grid[layer, pos])
        rec = max(0.0, (val - float(p_base)) / denom * 100.0) if abs(denom) > 1e-12 else 0.0
        out[comp] = {
            "component": comp,
            "layer": layer,
            "token_pos": pos,
            "restored_p": val,
            "recovery_pct": rec,
        }
    return out


def _reference_block(
    p_restore_all: float, p_clean: float, p_base: float
) -> Dict[str, float | bool]:
    diff = abs(float(p_restore_all) - float(p_clean))
    denom = float(p_clean) - float(p_base)
    fraction = (float(p_restore_all) - float(p_base)) / denom if abs(denom) > 1e-12 else 1.0
    return {
        "p_restore_all": float(p_restore_all),
        "p_clean": float(p_clean),
        "p_base": float(p_base),
        "abs_diff": float(diff),
        "restoration_fraction": float(fraction),
        "passed": bool(diff < 1e-4),
    }


@torch.inference_mode()
def logit_lens_curve(model, prompt_tokens: torch.Tensor, tid: int, L: int) -> List[float]:
    """Classic logit lens: p(target) at the final position after every layer.

    Entry ``i`` of the returned list is the target probability read out from the
    residual stream after layer ``i - 1`` (entry 0 is the token embedding). The
    last entry applies the final layernorm, so it matches the model's actual
    prediction. One cached forward pass — no restoration loop.
    """
    device = next(model.parameters()).device
    names = ["hook_embed"] + [f"blocks.{l}.hook_resid_post" for l in range(L)]
    _, cache = model.run_with_cache(prompt_tokens.to(device), names_filter=names)
    residuals = [cache["hook_embed"][0]] + [
        cache[f"blocks.{l}.hook_resid_post"][0] for l in range(L)
    ]
    w_u = model.unembed.W_U
    b_u = getattr(model.unembed, "b_U", None)
    out: List[float] = []
    for resid in residuals:
        logits = model.ln_final(resid) @ w_u
        if b_u is not None:
            logits = logits + b_u
        out.append(float(torch.softmax(logits[-1, :], dim=-1)[tid].item()))
    return out


def default_paraphrases(continuation: str) -> List[str]:
    """Heuristic meaning-preserving rewrites of the continuation.

    The study dataset carries no paraphrase field, so we derive two generic
    rewrites that keep the target token plausible as the completion. They are
    templates, not guaranteed paraphrases — the results view labels them as
    heuristic.
    """
    cont = " " + continuation.strip()
    variants: List[str] = []
    if " is " in cont:
        variants.append(cont.replace(" is ", " refers to ", 1))
        variants.append(cont.replace(" is ", " is commonly described as ", 1))
    elif " are " in cont:
        variants.append(cont.replace(" are ", " are known as ", 1))
    if not variants:
        variants.append(cont + ", medically speaking")
    return variants[:2]


@torch.enable_grad()
def head_attribution(
    prompt: str,
    subj_end: int,
    tid: int,
    seed: int,
    noise_mult: float,
    model_name: str = "gpt2-medium",
    foil: Optional[int] = None,
) -> Dict[str, Any]:
    """Rank attention heads by causal effect via attribution patching.

    With ``foil=None`` the objective is p(target). With a foil token id it is
    the logit difference logit(target) - logit(foil), which does not saturate
    as the probability approaches 0 or 1 and so keeps the first-order
    approximation closer to the real patching effect.

    Attribution patching (Nanda et al.) approximates the per-head effect of
    restoring clean ``hook_z`` activations in the corrupted forward pass:
    ``attr[head] = sum(grad_z * (z_clean - z_corrupt))``. One clean cached pass
    plus one corrupted pass with a backward sweep — no per-head restoration
    loop. Returned matrices are ``[L, H]`` sums over positions (all positions,
    and subject positions only). Positive values mean the head's clean
    contribution pushes the prediction toward the target.
    """
    model, device, embed_std, L = get_model(model_name)
    tokens = model.to_tokens(prompt).to(device)
    T = int(tokens.shape[1])
    n_heads = int(model.cfg.n_heads)
    gen = torch.Generator().manual_seed(int(seed))
    noise = (
        torch.randn(1, max(subj_end - 1, 0), model.cfg.d_model, generator=gen)
        .to(device)
        .to(torch.float32)
        * (float(noise_mult) * embed_std)
    )

    def add_noise(act, hook):
        act = act.clone()
        if subj_end > 1:
            act[:, 1:subj_end, :] = act[:, 1:subj_end, :] + noise
        return act

    z_names = [f"blocks.{l}.attn.hook_z" for l in range(L)]

    with torch.inference_mode():
        _, clean_cache = model.run_with_cache(tokens, names_filter=z_names)

    # Preserve paths through later attention layers. A frozen model may need
    # gradients enabled at the first captured activation; never detach later ones.
    z_store: Dict[str, torch.Tensor] = {}

    def capture_activation(name: str):
        def hook(act, hook):
            if not act.requires_grad:
                act = act.clone().requires_grad_(True)
            z_store[name] = act
            return act
        return hook

    hooks = [("hook_embed", add_noise)] + [(n, capture_activation(n)) for n in z_names]
    logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    if foil is None:
        p_corrupt = torch.softmax(logits[0, -1, :], dim=-1)[tid]
    else:
        p_corrupt = logits[0, -1, tid] - logits[0, -1, foil]
    # Request only activation gradients, without accumulating parameter .grad.
    gradients = torch.autograd.grad(p_corrupt, tuple(z_store[n] for n in z_names))

    attribution = np.zeros((L, n_heads), dtype=np.float32)
    attribution_subject = np.zeros((L, n_heads), dtype=np.float32)
    for l in range(L):
        name = z_names[l]
        z = z_store[name]
        grad = gradients[l]
        diff = clean_cache[name].detach()[0] - z.detach()[0]  # [T, H, D]
        attribution[l] = (grad[0] * diff).sum(dim=(0, 2)).detach().cpu().numpy()
        s_end = min(max(subj_end, 1), T)
        if s_end > 1:
            attribution_subject[l] = (grad[0, 1:s_end] * diff[1:s_end]).sum(dim=(0, 2)).detach().cpu().numpy()

    p_corrupt_val = float(p_corrupt.item())
    with torch.inference_mode():
        clean_out = model(tokens)
        p_clean = float(prob(clean_out, tid).item() if foil is None
                        else logit_diff(clean_out, tid, foil).item())
    return {
        "metric": "prob" if foil is None else "logit_diff",
        "p_clean": p_clean,
        "p_corrupt": p_corrupt_val,
        "attribution": attribution.tolist(),
        "attribution_subject": attribution_subject.tolist(),
        "n_heads": n_heads,
    }


def run_full_trace(
    subject: str,
    continuation: str,
    target: str,
    swap_subject: str,
    noise_mult: float = DEFAULT_NOISE_MULT,
    window: int = DEFAULT_WINDOW,
    seed: int = DEFAULT_SEED,
    seeds: Optional[Sequence[int]] = None,
    model_name: str = "gpt2-medium",
    foil: Optional[str] = None,
):
    model, device, embed_std, L = get_model(model_name)
    prompt = subject + continuation
    swap_prompt = swap_subject + continuation
    tid = encode_target(model, target)
    subj_end = int(model.to_tokens(subject).shape[1])
    foil_id, foil_auto = resolve_foil(model, model.to_tokens(swap_prompt).to(device), tid, foil)
    foil_text = model.tokenizer.decode([foil_id])
    labels = token_labels(model, prompt)
    swap_labels = token_labels(model, swap_prompt)

    # Resolve the seed set. A single seed reproduces the original behaviour;
    # several seeds give a seed-averaged heatmap plus a spread estimate.
    if seeds:
        seed_list = sorted({int(s) for s in seeds})
    else:
        seed_list = [int(seed)]
    if len(seed_list) > MAX_SEEDS:
        raise ValueError(f"At most {MAX_SEEDS} seeds can be averaged; got {len(seed_list)}.")

    p_clean_s, p_corrupt_s, p_ref_s = [], [], []
    ld_clean_s, ld_corrupt_s = [], []
    per_seed: List[Dict[str, np.ndarray]] = []
    per_seed_ld: List[Dict[str, np.ndarray]] = []
    ablation: Optional[Dict[str, Dict[str, List[float]]]] = None
    knockout: Optional[List[float]] = None
    for i, s in enumerate(seed_list):
        # Necessity/knockout diagnostics are computed once (first seed) to
        # bound runtime.
        pc, pcor, grids, pref, abl, ko, ld_s = trace(
            prompt, subj_end, tid, s, noise_mult, window, model_name,
            with_ablation=(i == 0), foil=foil_id,
        )
        ld_clean_s.append(ld_s["clean"])
        ld_corrupt_s.append(ld_s["corrupt"])
        per_seed_ld.append(ld_s["grids"])
        if abl is not None:
            ablation = abl
        if ko is not None:
            knockout = ko
        p_clean_s.append(pc)
        p_corrupt_s.append(pcor)
        p_ref_s.append(pref)
        per_seed.append(grids)

    gauss_grids = {
        c: np.mean(np.stack([g[c] for g in per_seed], axis=0), axis=0).astype(np.float32)
        for c in COMPS
    }
    p_clean = float(np.mean(p_clean_s))
    p_corrupt = float(np.mean(p_corrupt_s))
    p_corrupt_std = float(np.std(p_corrupt_s))
    p_ref = float(np.mean(p_ref_s))

    p_clean_swap, p_swap, swap_grids, p_ref_swap, swap_ld = trace_swap(
        prompt, swap_prompt, tid, window, model_name, foil=foil_id)

    gaussian_peak = _peak_for_grids(gauss_grids, p_corrupt, p_clean)
    swap_peak = _peak_for_grids(swap_grids, p_swap, p_clean)

    # Logit-difference view: seed-average the raw grids and baselines, then
    # express recovery as a fraction of the clean-minus-corrupted gap.
    ld_clean = float(np.mean(ld_clean_s))
    ld_corrupt = float(np.mean(ld_corrupt_s))
    ld_gauss = {
        c: normalise_recovery(np.mean(np.stack([g[c] for g in per_seed_ld], axis=0), axis=0),
                              ld_corrupt, ld_clean)
        for c in COMPS
    }
    ld_swap = {c: normalise_recovery(swap_ld["grids"][c], swap_ld["corrupt"], swap_ld["clean"])
               for c in COMPS}
    ld_gaussian_peak = _peak_for_grids(ld_gauss, 0.0, 1.0)
    ld_swap_peak = _peak_for_grids(ld_swap, 0.0, 1.0)
    clean_tokens_top1 = model.to_tokens(prompt).to(device)
    top1 = clean_top1_info(model, clean_tokens_top1, tid)

    # Logit lens: at which layer does the answer become readable on a clean pass?
    clean_tokens = model.to_tokens(prompt).to(device)
    lens = logit_lens_curve(model, clean_tokens, tid, L)

    # Head-level attribution patching (first seed): cheap linear estimate of
    # each attention head's causal effect on p(target).
    heads = head_attribution(prompt, subj_end, tid, seed_list[0], noise_mult, model_name)
    heads_ld = head_attribution(prompt, subj_end, tid, seed_list[0], noise_mult, model_name, foil=foil_id)

    def serialize(grids):
        return {k: v.tolist() for k, v in grids.items()}

    return {
        "meta": {
            "device": device,
            "model_name": model_name,
            "embed_std": embed_std,
            "n_layers": L,
            "components": COMPS,
            "noise_mult": float(noise_mult),
            "window": int(window),
            "seed": int(seed_list[0]),
            "seeds": seed_list,
            "n_seeds": len(seed_list),
            "foil": foil_text,
            "foil_id": foil_id,
            "foil_auto": foil_auto,
        },
        "input": {
            "subject": subject,
            "continuation": continuation,
            "target": target,
            "swap_subject": swap_subject,
            "prompt": prompt,
            "swap_prompt": swap_prompt,
            "target_id": tid,
        },
        "tokens": {
            "labels": labels,
            "swap_labels": swap_labels,
            "count": len(labels),
            "swap_count": len(swap_labels),
            "same_length": len(labels) == len(swap_labels),
        },
        "metrics": {
            "p_clean": p_clean,
            "p_corrupt": p_corrupt,
            "p_corrupt_std": p_corrupt_std,
            "corrupt_ratio": (p_corrupt / p_clean) if p_clean > 1e-12 else 0.0,
            "p_swap": p_swap,
            "p_clean_swap": p_clean_swap,
        },
        # Logit difference logit(target) - logit(foil) at the final position.
        "metrics_logit_diff": {
            "foil": foil_text,
            "foil_auto": foil_auto,
            "clean": ld_clean,
            "corrupt": ld_corrupt,
            "swap": float(swap_ld["corrupt"]),
            "clean_swap": float(swap_ld["clean"]),
            "gaussian_gap": ld_clean - ld_corrupt,
            "swap_gap": float(swap_ld["clean"] - swap_ld["corrupt"]),
        },
        # Clean-prompt top-1 check (competence beyond "non-trivial probability").
        "top1": top1,
        # `grids` is the seed-averaged heatmap (what the UI displays).
        "grids": {
            "gaussian": serialize(gauss_grids),
            "swap": serialize(swap_grids),
        },
        # Per-seed Gaussian grids for the variability view. Swap is deterministic.
        "grids_per_seed": [serialize(g) for g in per_seed],
        # Logit-difference recovery fractions (1.0 = full restoration), same
        # [L, T] shape as `grids`; seed-averaged Gaussian, deterministic swap.
        "grids_logit_diff": {
            "gaussian": serialize(ld_gauss),
            "swap": serialize(ld_swap),
        },
        "peaks_logit_diff": {
            "gaussian": ld_gaussian_peak,
            "swap": ld_swap_peak,
        },
        "peaks": {
            "gaussian": gaussian_peak,
            "swap": swap_peak,
        },
        "reference": {
            "gaussian": _reference_block(p_ref, p_clean, p_corrupt),
            "swap": _reference_block(p_ref_swap, p_clean_swap, p_swap),
        },
        # Logit lens: p(target) read from the residual stream after each layer
        # (entry 0 = embeddings, entry L = final prediction). Clean pass only.
        "lens": {
            "p_target_by_layer": lens,
            "position": "final",
        },
        # Paired-ablation necessity curves (first seed): p(target) when the
        # clean activation at the subject/final positions is replaced by its
        # corrupted counterpart. Low values mark layers the answer depends on.
        "ablation": ablation,
        "ablation_seed": int(seed_list[0]) if ablation is not None else None,
        # Attention knockout (first seed): p(target) with subject->final
        # attention blocked at each single layer. Low values mark the layers
        # that transfer subject information to the prediction site.
        "knockout": (
            {"p_target_by_layer": knockout, "blocked": "subject -> final"}
            if knockout is not None
            else None
        ),
        # Per-head attribution patching (first seed): [L, H] matrices of the
        # linearised causal effect of each head's hook_z on p(target).
        "heads": heads,
        "heads_logit_diff": heads_ld,
    }


def validate_inputs(subject: str, continuation: str, target: str, swap_subject: str,
                    model_name: str = "gpt2-medium"):
    model, _, _, _ = get_model(model_name)
    prompt = subject + continuation
    swap_prompt = swap_subject + continuation
    prompt_tokens = model.to_tokens(prompt)
    swap_tokens = model.to_tokens(swap_prompt)
    subj_tokens = model.to_tokens(subject)
    swap_subj_tokens = model.to_tokens(swap_subject)
    target_ids = model.tokenizer.encode(target, add_special_tokens=False)
    return {
        "prompt": prompt,
        "swap_prompt": swap_prompt,
        "prompt_token_count": int(prompt_tokens.shape[1]),
        "swap_prompt_token_count": int(swap_tokens.shape[1]),
        "subject_token_count": int(subj_tokens.shape[1]),
        "swap_subject_token_count": int(swap_subj_tokens.shape[1]),
        "same_length": int(prompt_tokens.shape[1]) == int(swap_tokens.shape[1]),
        "target_token_count": len(target_ids),
        "target_id": int(target_ids[0]) if target_ids else None,
        "prompt_labels": token_labels(model, prompt),
        "swap_labels": token_labels(model, swap_prompt),
    }
