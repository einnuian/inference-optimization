import unittest

import torch

from training.reuse.bound import audit, blocks, group_counts, lists, summarize, validate


class TestBounds(unittest.TestCase):
    def test_all_certificates_recover_the_dense_winner(self):
        for dtype in [torch.float32, torch.bfloat16]:
            g = torch.Generator().manual_seed(47)
            b, c = torch.randn((2, 75, 53), generator=g).to(dtype).unbind()
            b[:3] = b[:3].round()
            c[:3] = c[:3].round()
            y = b+c
            truth, stats = audit(b, c, (5, 16), (2, 7, 15), (1, 3, 4))
            self.assertTrue(torch.equal(truth, y.argmax(1)))
            for (kind, k), (same, ok, low, seeded) in stats.items():
                if kind == "dual":
                    self.assertTrue((~ok | same).all())
                if not kind.startswith("block"):
                    continue
                self.assertTrue((low <= seeded).all())
                width = int(kind[5:])
                upper = blocks(b, width).amax(-1)+blocks(c, width).amax(-1)
                order = upper.argsort(dim=1, descending=True, stable=True)
                slots = torch.arange(53)[None, :]//width
                tested = (order[:, :k, None] == slots[:, None]).any(1)
                guessed = y.masked_fill(~tested, -torch.inf).argmax(1)
                self.assertTrue(((guessed == truth) | ~ok).all())
                self.assertTrue((ok == (upper.gather(1, order[:, k:k+1]) < y.amax(1, keepdim=True))
                                      .squeeze(1)).all() if k < order.size(1) else bool(ok.all()))

    def test_tie_requires_a_fallback(self):
        x = torch.tensor([[4., 0., 2., 0.]])
        z = torch.tensor([[0., 4., 2., 0.]])
        dense = x+z
        p, q = x.argsort(1, descending=True), z.argsort(1, descending=True)
        one, both, exact = lists(x, z, dense, p, q, 1)
        self.assertTrue(bool(one & both))
        self.assertFalse(bool(exact))
        lo, hi = group_counts(x, z, dense, p[:, :1], 2)
        self.assertEqual((int(lo), int(hi)), (2, 2))
        a = torch.ones_like(x)
        _, data = audit(a, a, (2,), (1,), (1, 2))
        self.assertFalse(bool(data["block2", 1][1]))
        self.assertTrue(bool(data["block2", 2][1]))

    def test_both_shortlists_can_miss_an_interior_maximum(self):
        b = torch.tensor([[6., 1., 5., -2.]])
        c = torch.tensor([[0., 7., 4., -1.]])
        t, data = audit(b, c, (2,), (1, 2), (1, 2))
        self.assertEqual(int(t), 2)
        self.assertFalse(bool(data["dual", 1][0]))
        self.assertFalse(bool(data["dual", 1][1]))
        self.assertTrue(bool(data["dual", 2][1]))

    def test_group_bound_and_per_proposal_reporting(self):
        x = torch.tensor([[1., 0., 2.], [1., 2., 9.]])
        z = torch.tensor([[1., 0., 0.], [0., 1., 6.]])
        _, d = audit(x, z, (2,), (1,), (1,))
        data = [d["block2", 1]]*7
        r = summarize(data, [0, 1], 7)
        self.assertEqual((r["blocks"], r["decisions"], r["certified"], r["certified_block"]),
                         (2, 14, 7, 1))
        self.assertEqual(summarize(data, [1], 7)["certified"], 7)
        self.assertEqual(r["required_groups"], 21)
        self.assertEqual(r["same"], "")

    def test_reject_nonfinite_and_mismatched_scores(self):
        for x, y in [(torch.ones(3), torch.ones(3)), (torch.ones(1, 3), torch.ones(1, 2)),
                     (torch.ones(1, 2), torch.tensor([[1., float("nan")]]))]:
            with self.assertRaises(ValueError):
                validate(x, y)
        with self.assertRaises(ValueError):
            audit(torch.ones(1, 3), torch.ones(1, 3), (2,), (3,), (1,))


if __name__ == "__main__":
    unittest.main()
