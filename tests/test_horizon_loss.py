"""Compare shared teacher supervision with separate full-vocabulary gradients."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from test_compact import TOY, ROW, Frozen
from training.reuse.compact import Compact
from training.reuse.continuation import Continuation
from training.reuse.horizon_loss import frame, paired_backward
from training.reuse.horizons import resize
from training.reuse.supervision import distill


class PairedSupervision(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(32)
        self.target = Frozen()
        self.row = dict(prompt_ids=[4, 2, 4], completion_ids=list(range(17))*2)
        self.cuts = [2, 7, 32, 33, 13]

    def test_distillation_uses_one_forward_and_exact_unrounded_derivatives(self):
        for original in (Compact(TOY), Continuation("same-row", TOY), Continuation("adapter", TOY)):
            for width in (7, 15):
                a = resize(original, width)
                b = resize(a, width+8)
                refs = deepcopy((a, b))
                with patch.object(self.target, "model", wraps=self.target.model) as run:
                    stats = paired_backward(a, b, self.target, self.row, self.cuts, 8, chunk=2)
                    self.assertEqual(run.call_count, 1)
                small, full = [w for _, w in stats]
                torch.testing.assert_close(small, full[:width])
                self.assertGreater(float(full[width:].sum()), 0)
                for m, ref, (actual, w) in zip((a, b), refs, stats, strict=True):
                    loss, expected = distill(ref, self.target, self.row, self.cuts, "prefix")
                    (loss/8).backward()
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(w.sum(), actual[7])
                    for x, y in zip(m.parameters(), ref.parameters(), strict=True):
                        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)
                self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    def test_unique_positions_cover_overlaps_and_short_labels(self):
        a = Compact(TOY)
        b = resize(a, 15)
        data = frame(self.target, b.c, ROW, [0, 1, 2, 3])
        self.assertEqual(data.logits.shape, (4, TOY.vocab))
        self.assertEqual(data.lookup[:, 1].tolist(), [1, 2, 3, 3])
        self.assertEqual(data.valid.sum(1).tolist(), [4, 3, 2, 1])
        with self.assertRaises(ValueError):
            paired_backward(a, b, self.target, ROW, [0, 0], 8)
        with self.assertRaises(ValueError):
            paired_backward(a, resize(a, 15, nested=False), self.target, ROW, [0, 1], 8)
        with self.assertRaises(ValueError):
            paired_backward(a, b, self.target.requires_grad_(True), ROW, [0, 1], 8)

    def test_bfloat16_frozen_head_and_partial_chunk(self):
        a = Compact(TOY)
        b = resize(a, 15)
        refs = deepcopy((a, b))
        stats = paired_backward(a, b, self.target.bfloat16(), self.row, self.cuts, 8, chunk=3)
        for m, ref, (x, w) in zip((a, b), refs, stats, strict=True):
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(w.numel(), m.c.slots)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertGreater(float(m.positions.grad[-1].norm()), 0)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, expected = distill(ref, self.target, self.row, self.cuts, "prefix")
            (loss/8).backward()
            torch.testing.assert_close(x, expected, atol=1e-5, rtol=1e-4)
            def grad(net):
                return torch.cat([p.grad.flatten() for p in net.parameters()])
            relative = torch.linalg.norm(grad(m)-grad(ref))/torch.linalg.norm(grad(ref))
            self.assertLess(float(relative), .02)
