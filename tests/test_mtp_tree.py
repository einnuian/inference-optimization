from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.compact import Compact, Config, Transition
from training.reuse.decode import decode_head
from training.reuse.mtp_tree import MarkovTree, propose, shortlist


class TestAdapter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        emb = nn.Embedding(79, 8)
        out = nn.Linear(8, 79, bias=False)
        dspark = NS(markov_head_type="vanilla", markov_w1=emb, markov_w2=out,
                    compute_step_bias=lambda x, h: out(emb(x)))
        c = Config(target=16, vocab=79, taps=(1,), width=16, ffn=32, heads=2, layers=1, rank=8)
        compact = Transition(Compact(c), nn.Embedding(79, 16))
        self.heads = (dspark, compact)
        self.base = torch.randn(3, 7, 79)
        self.ids = torch.tensor([28, 39, 57])

    def test_table_reproduces_both_dense_heads(self):
        for h in self.heads:
            full = decode_head(NS(markov_head=h), self.base, self.ids)
            for mode in ("parallel", "recursive"):
                grid = propose(h, self.base, self.ids, mode)
                for i in range(7):
                    previous = self.ids[:, None].expand(-1, 16) if i == 0 else grid.candidates[:, i-1]
                    dense = h.compute_step_bias(previous, None) + self.base[:, i:i+1]
                    desired = dense.gather(-1, grid.candidates[:, i:i+1].expand(-1, 16, -1))
                    torch.testing.assert_close(grid.scores[:, i], desired)
                self.assertTrue(torch.equal(grid.chain()[:, 0], full[:, 0]))
                if mode == "recursive":
                    self.assertTrue(torch.equal(grid.chain(), full))
                adapter = MarkovTree(mode)
                chosen = adapter.select(h, self.base, self.ids)
                self.assertEqual(chosen.shape, (3, 15))
                self.assertEqual(adapter.tree.visible.shape, (3, 15, 15))
                self.assertTrue((adapter.tree.depth <= 7).all())
                self.assertTrue(torch.equal(chosen, grid.tree().tokens(grid.candidates)))
                self.assertTrue(torch.equal(grid.tree(7, 7).tokens(grid.candidates), grid.chain()))

    def test_ties_preserve_winner_and_unique_ids(self):
        chosen = shortlist(torch.zeros(2, 7, 79), 16)
        self.assertTrue((chosen[:, :, 0] == 0).all())
        self.assertTrue((chosen[:, :, 1:] > chosen[:, :, :-1]).all())
        with self.assertRaises(ValueError):
            propose(None, self.base, self.ids, "parallel")
        with self.assertRaises(ValueError):
            propose(self.heads[0], self.base, self.ids, "other")
        with self.assertRaises(ValueError):
            shortlist(self.base, 2)

    def test_no_reverse_dependency_in_shortlist(self):
        y = self.base.clone()
        y[:, 3:] *= -50
        for h in self.heads:
            for mode in ("parallel", "recursive"):
                a = propose(h, self.base, self.ids, mode)
                b = propose(h, y, self.ids, mode)
                self.assertTrue(torch.equal(a.candidates[:, :3], b.candidates[:, :3]))
                self.assertTrue(torch.equal(a.scores[:, :3], b.scores[:, :3]))
