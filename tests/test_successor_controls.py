"""Match nonlinear current-candidate calibration and four control alignments."""
from unittest import TestCase

import torch

from test_successor import grid
from test_successor_compare import item
from training.reuse import successor as s
from training.reuse.successor_compare import train, score
from training.reuse.successor_controls import compare


class Specificity(TestCase):
    def test_rank_ties(self):
        raw = torch.tensor([[2., 4., 4., 3.]+[-1.]*12])
        z = s.shape_features(raw)
        self.assertTrue(torch.equal(z[:, :, 0], raw.softmax(-1)))
        self.assertTrue(torch.equal(z[0, 1], z[0, 2]))
        self.assertEqual(z[0, 1, 1], 0.)
        self.assertEqual(z[0, 0, 1], .5)
        idx = torch.arange(15, -1, -1)
        self.assertTrue(torch.allclose(s.shape_features(raw[:, idx]), z[:, idx]))

    def test_specificity(self):
        rows = s.inputs(grid())
        w = torch.tensor([.1]*6+[.7, -.6, .9, -.4])
        local = s.conditional(rows, "shape", w[:8])
        y = s.conditional(rows, "augmented", w)
        for k, offset in s.SHIFTS.items():
            zero = torch.cat((w[:8], torch.zeros(2)))
            self.assertTrue(torch.equal(s.conditional(rows, k, zero), local))
            pred = s.conditional(rows, k, w)
            self.assertTrue(torch.equal(pred[:, -1], local[:, -1]))
            raw = local+(rows.successor @ w[-2:]).roll(offset, -1).unsqueeze(-2)
            self.assertTrue(torch.allclose(pred, raw.log_softmax(-1), atol=1.e-6))
            if offset:
                self.assertFalse(torch.equal(y, pred))
        with self.assertRaises(ValueError):
            s.conditional(rows, "shape", w)

    def test_compare(self):
        a, b = [item(i) for i in range(12)], [item(i) for i in range(12, 20)]
        m, chosen, _ = train(a, s.SPECIFICITY)
        even, _, _ = train(a)
        for k in s.MODES:
            self.assertTrue(torch.equal(m.coefficients[k], even.coefficients[k]))
        rows = [score(m, chosen, x) for x in b]
        values = compare(rows)
        self.assertEqual(len(values), 9)
        self.assertEqual({r["before"] for r in values if r["after"] == "augmented"},
                         {"shape", "aligned", "shift_1", "shift_5", "shift_8", "shift_13"})
        for r in values:
            self.assertEqual(r["wins"]+r["ties"]+r["losses"], len(b))
            self.assertEqual(r["labels"], sum(x["present"] for x in rows))
        with self.assertRaises(ValueError):
            compare(rows+rows)
