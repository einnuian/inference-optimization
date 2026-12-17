import unittest
from types import SimpleNamespace

import torch

from training.reuse.decode import decode_head
from training.reuse.extension import shortlist, view, visits


class Extension(unittest.TestCase):
    def test_visibility(self):
        starts = torch.tensor([0, 3, 6])
        for mode in ("open", "tail", "stair", "read"):
            pos, mask = view(starts, 10, 15, mode)
            for branch, start in enumerate(starts.tolist()):
                for i in range(15):
                    self.assertEqual(int(pos[0, 15*branch+i]), start+i)
                    actual = torch.where(mask[0, 0, 15*branch+i])[0].tolist()
                    n = 7
                    if mode == "open" or mode == "tail" and i >= 7:
                        n = 15
                    if mode == "stair":
                        n = max(7, i+1)
                    self.assertEqual(actual, list(range(start))+[10+15*branch+j for j in range(n)])

    def test_full_shortlist(self):
        g = torch.Generator().manual_seed(432)
        w = torch.randn((8, 4), generator=g)
        w2 = torch.randn((8, 4), generator=g)
        m = SimpleNamespace(markov_head=SimpleNamespace(
            markov_w1=lambda t: w[t], markov_w2=SimpleNamespace(weight=w2),
            markov_head_type="vanilla", compute_step_bias=lambda t, h: w[t]@w2.T))
        ids = torch.tensor([7, 1, 0])
        base = torch.randn((3, 15, 8), generator=g)
        for _ in range(2):
            self.assertTrue(torch.equal(shortlist(m, base, ids, 8), decode_head(m, base, ids)))
            base.zero_()
            w.zero_()

    def test_visits(self):
        self.assertEqual(visits([3, 1, 1, 2, 1]), [0, 3])
        self.assertRaises(ValueError, visits, [1, 2])
        self.assertRaises(ValueError, visits, [0])
