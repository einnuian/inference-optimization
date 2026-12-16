"""Confirm that extending a Compact block cannot read through its new positions."""
from copy import deepcopy
import unittest

import torch

from test_compact import TOY, Frozen
from training.reuse.compact import Compact
from training.reuse.continuation import Continuation
from training.reuse.horizons import mask, resize, restore
from training.reuse.supervision import backward_prefix, distill


class Horizons(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.models = (Compact(TOY), *(Continuation(x, TOY) for x in ("same-row", "adapter")))
        for net in self.models[1:]:
            torch.nn.init.normal_(net.gate.weight, std=.5)
        self.features = [torch.randn(27, TOY.target) for _ in TOY.taps]
        self.a = torch.tensor([1, 4, 12, 23])
        self.v = torch.randn(len(self.a), TOY.target)

    def forward(self, m):
        return m(m.memory(self.features), self.a, self.v)

    def test_visibility_and_expansion(self):
        self.assertTrue(mask(7, 4).all())
        visibility = mask(23, 4)[0, 0]
        self.assertEqual(visibility.sum(1).tolist(), [11]*7+[19]*8+[27]*8)
        for m in self.models:
            before = self.forward(m)
            rng = torch.random.get_rng_state()
            wide = resize(m, 15)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertTrue(torch.equal(wide.positions, resize(m, 15).positions))
            self.assertEqual(sum(p.numel() for p in wide.parameters())-sum(p.numel() for p in m.parameters()),
                             8*TOY.width)
            self.assertTrue(torch.equal(wide.positions[:7], m.positions))
            torch.testing.assert_close(self.forward(wide)[:, :7], before)
            deep = resize(wide, 23)
            torch.testing.assert_close(self.forward(deep)[:, :15], self.forward(wide))
            torch.testing.assert_close(self.forward(resize(deep, 7)), before)
            self.assertFalse(torch.allclose(self.forward(resize(m, 15, nested=False))[:, :7], before))

    def test_later_rows_have_no_gradient_path_to_inherited_predictions(self):
        for m in self.models:
            wide = resize(m, 15)
            x = self.forward(wide)
            x[:, :7].sum().backward()
            self.assertGreater(float(wide.positions.grad[:7].abs().sum()), 0)
            self.assertEqual(float(wide.positions.grad[7:].abs().sum()), 0)
            with torch.no_grad():
                wide.positions[7:] *= 100.
            y = self.forward(wide)
            self.assertTrue(torch.equal(x[:, :7], y[:, :7]))
            self.assertFalse(torch.equal(x[:, 7:], y[:, 7:]))

    def test_checkpoint_and_invalid_controls(self):
        m = self.models[0]
        deep = resize(m, 15)
        state = deepcopy(deep.state_dict())
        self.assertNotIn("slot_visibility", state)
        copy = restore(m, 15, state)
        self.assertTrue(torch.equal(self.forward(deep), self.forward(copy)))
        for d in (0, 8, 23):
            with self.assertRaises(ValueError):
                resize(m, d)
        with self.assertRaises(ValueError):
            resize(resize(m, 15, nested=False), 23)
        state["positions"][7, 1] = float("nan")
        with self.assertRaises(ValueError):
            restore(m, 15, state)

    def test_tail_supervision_and_chunked_gradients(self):
        target = Frozen()
        row = dict(prompt_ids=[2, 4, 1], completion_ids=[i%16 for i in range(24)])
        cuts = [0, 6, 12, 20, 23]
        for student in self.models:
            for d in (7, 15, 23):
                m = resize(student, 15) if d > 7 else resize(student, 7)
                if d == 23:
                    m = resize(m, 23)
                other = deepcopy(m)
                loss, stats = distill(m, target, row, cuts, "prefix")
                (loss/8).backward()
                chunked = backward_prefix(other, target, row, cuts, 8, chunk=2)
                self.assertEqual(int(stats[6]), sum(min(d, 24-i) for i in cuts))
                torch.testing.assert_close(stats, chunked)
                self.assertTrue((m.positions.grad.norm(dim=-1)>0).all())
                for a, b in zip(m.parameters(), other.parameters(), strict=True):
                    torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=1e-5)
        self.assertTrue(all(v.grad is None for v in target.parameters()))
