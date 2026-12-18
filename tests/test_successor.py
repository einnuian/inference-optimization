"""Prove direction, visibility and normalization of next-row corrections."""
from unittest import TestCase

import torch

from training.reuse import successor as s


def grid(n=12, d=7):
    g = torch.Generator().manual_seed(332)
    return torch.randn(n, d, 16, 16, generator=g)


def sample(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(32, 7, 16, 16, generator=g)
    y = torch.randint(0, 16, (32, 7), generator=g)
    y[::4, 1] = -1
    return s.observations(s.inputs(x), y)


class Successor(TestCase):
    def test_link(self):
        x = grid()
        a = s.inputs(x)
        self.assertTrue(torch.equal(a.successor[:, -1], torch.zeros_like(a.successor[:, -1])))
        self.assertTrue(torch.allclose(a.successor.mean(-2), torch.zeros(12, 7, 2), atol=3.e-7))
        # Permuting predecessor rows in slot three permutes the features of slot two.
        x[:, 2] = x[:, 2].roll(8, 1)
        b = s.inputs(x)
        self.assertTrue(torch.allclose(a.successor[:, 1].roll(8, 1), b.successor[:, 1], atol=3.e-7))
        self.assertTrue(torch.equal(a.successor[:, 0], b.successor[:, 0]))
        self.assertTrue(torch.equal(a.successor[:, 2:], b.successor[:, 2:]))
        uniform = s.inputs(torch.zeros_like(x))
        self.assertEqual(float(uniform.successor.abs().max()), 0.)

    def test_reachable_and_padding(self):
        x = grid(4)
        y = torch.tensor([[3, -1, 8, 2, 2, 5, 0], [-1]*7, [7]*7, [4]*7])
        data = s.inputs(x)
        seen, truth = s.observations(data, y)
        self.assertEqual(truth.tolist(), [3, -1, -1, 7, 7, 4])
        self.assertTrue(torch.equal(seen.scores[1], data.scores[0, 1, 3]))
        self.assertTrue(torch.equal(seen.scores[4], data.scores[2, 1, 7]))
        # Changes after the first missing token have no effect on supervision.
        y[0, 2:] = 13
        other, after = s.observations(data, y)
        self.assertTrue(torch.equal(truth, after))
        self.assertTrue(torch.equal(seen.current, other.current))

    def test_prediction_uses_only_scores(self):
        data = s.inputs(grid())
        w = torch.tensor([.2, -.1, .1, .1, .3, 1.2, 0., 0.])
        base = s.conditional(data, "current", w[:6])
        for mode in s.MODES[1:]:
            self.assertTrue(torch.equal(base, s.conditional(data, mode, w)))
        w[-1] = 8.
        real = s.conditional(data, "aligned", w)
        fake = s.conditional(data, "rotated", w)
        self.assertFalse(torch.equal(real, fake))
        self.assertTrue(torch.equal(base[:, -1], real[:, -1]))
        self.assertTrue(torch.allclose(real.exp().sum(-1), torch.ones_like(real[..., 0]), atol=5.e-7))

    def test_chain(self):
        for d in (7, 15, 31):
            x = grid(8, d)
            rows = s.inputs(x)
            for i in range(len(x)):
                lane = 0
                for j in range(d):
                    lane = int(x[i,j,lane].argmax())
                    self.assertEqual(float(rows.chain[i, j, lane]), 1.)

    def test_fit_and_apply(self):
        samples = [sample(i) for i in range(10)]
        trained = s.fit(samples)
        self.assertTrue(0 < trained.present < trained.population)
        data = s.inputs(grid())
        support = torch.sigmoid(data.current @ trained.mass)
        for mode in s.MODES:
            pred = trained.apply(data, mode)
            self.assertTrue(torch.allclose(pred.exp().sum(-1), support, atol=5.e-7))
            self.assertTrue((pred <= 0).all())
        rows, y = samples[0]
        with self.assertRaises(ValueError):
            s.fit([(rows, y.clamp_min(0))])

    def test_bad_inputs(self):
        for x in (grid(0), grid(d=16), grid()*torch.nan, grid()[:, :, :15]):
            with self.assertRaises(ValueError):
                s.inputs(x)
        with self.assertRaises(ValueError):
            s.observations(s.inputs(grid()), torch.full((12, 7), -2))
