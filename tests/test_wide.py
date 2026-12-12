import unittest
from types import SimpleNamespace

import torch

from training.reuse.decode import decode_head
from training.reuse.extension import shortlist
from training.reuse.wide import indexed, prefix_maps, WideDraft


class TestWide(unittest.TestCase):
    def test_prefix_maps(self):
        g = torch.Generator().manual_seed(81)
        for n in [1, 2, 3, 6, 7, 8, 11, 15]:
            a = torch.randint(9, (8, n, 9), generator=g)
            index = torch.zeros(8, 1, dtype=torch.long)
            out = []
            for t in range(n):
                index = a[:, t].gather(-1, index)
                out.append(index)
            self.assertTrue(torch.equal(prefix_maps(a), torch.stack(out, dim=1)))

    @torch.inference_mode()
    def test_indexed_path(self):
        g = torch.Generator().manual_seed(52)
        for n in [1, 7, 15]:
            u, v = [torch.randn(30, 8, generator=g) for _ in range(2)]
            model = SimpleNamespace(markov_head=SimpleNamespace(
                markov_head_type="vanilla", markov_w1=lambda t: u[t],
                markov_w2=SimpleNamespace(weight=v), compute_step_bias=lambda t, h: u[t] @ v.T))
            base = torch.randn(4, n, 30, generator=g)
            ids = torch.randint(30, (4,), generator=g)
            for _ in range(2):
                full = decode_head(model, base, ids)
                self.assertTrue(torch.equal(indexed(model, base, ids, 30), full))
                self.assertTrue(torch.equal(indexed(model, base, ids, 8), shortlist(model, base, ids, 8)))
                u.zero_()
                base.zero_()

    def test_reject_invalid_mode(self):
        self.assertRaises(ValueError, WideDraft, None, "read-16-index")
        self.assertRaises(ValueError, WideDraft, None, "invalid-15-index")
