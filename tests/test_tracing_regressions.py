"""Focused regressions; no downloaded weights or GPU required.

Run: python -m unittest discover -s tests -v
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

import p02_tracing_core as core
from web.backend import main


class TinyAttentionModel(torch.nn.Module):
    """Two attention sites with both a direct and a downstream causal path."""

    def __init__(self, frozen):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7), requires_grad=not frozen)
        self.cfg = SimpleNamespace(d_model=1, n_heads=1)

    def to_tokens(self, prompt):
        return torch.tensor([[0, 1]])

    def run_with_hooks(self, tokens, fwd_hooks=(), capture=None):
        def apply(name, value):
            for hook_name, fn in fwd_hooks:
                if hook_name == name:
                    value = fn(value, None)
            if capture is not None:
                capture[name] = value.clone()
            return value

        x = apply("hook_embed", torch.tensor([[[0.1], [0.2]]]))
        first = apply("blocks.0.attn.hook_z", x.unsqueeze(2) * self.weight)
        second = apply("blocks.1.attn.hook_z", 2 * first)
        score = (first + second).sum(dim=(2, 3))
        return torch.stack((score, torch.zeros_like(score)), dim=-1)

    def run_with_cache(self, tokens, names_filter):
        cache = {}
        logits = self.run_with_hooks(tokens, capture=cache)
        return logits, cache

    def forward(self, tokens):
        return self.run_with_hooks(tokens)


class TargetValidationTests(unittest.TestCase):
    def test_core_rejects_empty_and_multitoken_answers(self):
        for ids in ([], [10, 20]):
            model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: ids))
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "exactly one token"):
                core.encode_target(model, "answer")
        model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: [10]))
        self.assertEqual(core.encode_target(model, " liver"), 10)

    def test_api_rejects_invalid_target_before_inference(self):
        client = TestClient(main.app)
        main._TRACE_CACHE.clear()
        for count in (0, 2):
            with patch.object(main, "validate_inputs", return_value={"target_token_count": count}), \
                 patch.object(main, "run_full_trace") as trace:
                for route in ("/api/validate", "/api/trace"):
                    response = client.post(route, json={"target": "invalid answer"})
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("exactly one token", response.json()["detail"])
                trace.assert_not_called()


class HeadAttributionTests(unittest.TestCase):
    def test_gradients_match_fractional_patching_with_downstream_paths(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                model = TinyAttentionModel(frozen)
                # Existing parameter gradients must not be overwritten or accumulated.
                model.weight.grad = torch.tensor(5.0)
                with patch.object(core, "get_model", return_value=(model, "cpu", 0.1, 2)):
                    result = core.head_attribution("example", 2, 0, 7, 3.0)
                self.assertEqual(model.weight.grad.item(), 5.0)
                tokens = model.to_tokens("example")
                noise = torch.randn(1, 1, 1, generator=torch.Generator().manual_seed(7)) * 0.3

                def corrupt(act, hook):
                    out = act.clone()
                    out[:, 1:2] += noise
                    return out

                with torch.no_grad():
                    _, clean = model.run_with_cache(tokens, [])
                    corrupted = {}
                    model.run_with_hooks(tokens, [("hook_embed", corrupt)], capture=corrupted)
                    for layer in range(2):
                        name = f"blocks.{layer}.attn.hook_z"
                        difference = clean[name] - corrupted[name]

                        def probability(alpha):
                            def restore(act, hook):
                                return act + alpha * difference
                            logits = model.run_with_hooks(tokens, [("hook_embed", corrupt), (name, restore)])
                            return core.prob(logits, 0).item()

                        epsilon = 0.01
                        measured_slope = (probability(epsilon) - probability(-epsilon)) / (2 * epsilon)
                        np.testing.assert_allclose(result["attribution"][layer][0], measured_slope,
                                                   rtol=0.002, atol=2e-6)
                        # Only the subject token was corrupted in this toy network.
                        np.testing.assert_allclose(result["attribution_subject"][layer],
                                                   result["attribution"][layer])


class LogitDifferenceTests(unittest.TestCase):
    def test_logit_diff_head_attribution_matches_fractional_patching(self):
        """With a foil token the objective is logit(target)-logit(foil)."""
        model = TinyAttentionModel(frozen=False)
        with patch.object(core, "get_model", return_value=(model, "cpu", 0.1, 2)):
            result = core.head_attribution("example", 2, 0, 7, 3.0, foil=1)
        self.assertEqual(result["metric"], "logit_diff")
        tokens = model.to_tokens("example")
        noise = torch.randn(1, 1, 1, generator=torch.Generator().manual_seed(7)) * 0.3

        def corrupt(act, hook):
            out = act.clone()
            out[:, 1:2] += noise
            return out

        with torch.no_grad():
            _, clean = model.run_with_cache(tokens, [])
            corrupted = {}
            model.run_with_hooks(tokens, [("hook_embed", corrupt)], capture=corrupted)
            for layer in range(2):
                name = f"blocks.{layer}.attn.hook_z"
                difference = clean[name] - corrupted[name]

                def score(alpha):
                    def restore(act, hook):
                        return act + alpha * difference
                    logits = model.run_with_hooks(tokens, [("hook_embed", corrupt), (name, restore)])
                    return core.logit_diff(logits, 0, 1).item()

                slope = (score(0.01) - score(-0.01)) / 0.02
                np.testing.assert_allclose(result["attribution"][layer][0], slope, rtol=0.002, atol=2e-6)

    def test_logit_diff_does_not_saturate_like_probability(self):
        """A probability near 1 flattens (gradient ~ 0); the logit difference does not."""
        logits = torch.tensor([[[12.0, 0.0, -3.0]]], requires_grad=True)
        p = core.prob(logits, 0)
        ld = core.logit_diff(logits, 0, 1)
        grad_p, = torch.autograd.grad(p.sum(), logits, retain_graph=True)
        grad_ld, = torch.autograd.grad(ld.sum(), logits)
        self.assertLess(abs(float(grad_p[0, 0, 0])), 1e-4)
        self.assertAlmostEqual(float(grad_ld[0, 0, 0]), 1.0)

    def test_normalise_recovery_is_fraction_of_gap(self):
        grid = np.array([[2.0, 4.0, 6.0]], dtype=np.float32)
        out = core.normalise_recovery(grid, base=2.0, clean=6.0)
        np.testing.assert_allclose(out, [[0.0, 0.5, 1.0]])
        # A degenerate gap yields zeros instead of dividing by ~0.
        self.assertTrue((core.normalise_recovery(grid, base=3.0, clean=3.0) == 0).all())

    def test_foil_must_be_single_token_and_differ_from_target(self):
        model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: [10]),
                                parameters=lambda: iter([torch.zeros(1)]))
        with self.assertRaisesRegex(ValueError, "differ"):
            core.resolve_foil(model, torch.tensor([[0]]), 10, " liver")
        model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: [10, 11]))
        with self.assertRaisesRegex(ValueError, "exactly one token"):
            core.resolve_foil(model, torch.tensor([[0]]), 5, " two tokens")

    def test_top1_info_reports_rank(self):
        class Model:
            tokenizer = SimpleNamespace(decode=lambda ids: f"tok{ids[0]}")
            def __call__(self, tokens):
                return torch.tensor([[[0.0, 3.0, 1.0, 2.0]]])
        info = core.clean_top1_info(Model(), torch.tensor([[0]]), tid=3)
        self.assertEqual(info["top1_token"], "tok1")
        self.assertEqual(info["target_rank"], 2)
        self.assertFalse(info["is_top1"])
        self.assertTrue(core.clean_top1_info(Model(), torch.tensor([[0]]), tid=1)["is_top1"])

    def test_api_rejects_negative_seed_in_seed_list(self):
        client = TestClient(main.app)
        response = client.post("/api/trace", json={"seeds": [-1]})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
