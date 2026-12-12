import unittest

import torch

from test_compact import Frozen, ROW, TOY
from training.reuse.overlap import OverlapDraft, backward_turn
from training.reuse.signals import TERMS, contribution, shared, summarize
from training.reuse.supervision import distill


class TestSignals(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model, self.target = OverlapDraft(TOY), Frozen()

    def test_components_sum_to_the_actual_batch_gradient(self):
        parts = {}
        for cuts in ([0, 1], [2]):
            stats = contribution(self.model, self.target, ROW, cuts, 2, parts)
            self.assertTrue(0 <= stats["overlap"] <= 1)
            self.assertTrue(0 <= stats["recorded_top"] <= stats["positions"])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        measures = summarize(parts)
        for name, x in measures.items():
            if name.endswith("_cos"):
                self.assertLessEqual(abs(x), 1.000001)
        for cuts in ([0, 1], [2]):
            backward_turn(self.model, self.target, ROW, cuts, 2)
        for i, p in enumerate(shared(self.model)):
            torch.testing.assert_close(sum(parts[k][i] for k in TERMS[:3]), p.grad,
                                       atol=1e-6, rtol=1e-5)
        self.model.zero_grad(set_to_none=True)
        for cuts in ([0, 1], [2]):
            loss, _ = distill(self.model, self.target, ROW, cuts, "prefix")
            (loss/2).backward()
        for g, p in zip(parts["prefix"], shared(self.model)):
            torch.testing.assert_close(g, p.grad)
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    def test_refuse_degenerate_and_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            summarize({})
        with self.assertRaises(ValueError):
            summarize({k: [torch.zeros(3)] for k in TERMS})
        self.target.head.requires_grad_(True)
        with self.assertRaises(ValueError):
            contribution(self.model, self.target, ROW, [0], 1, {})
