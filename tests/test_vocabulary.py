from types import SimpleNamespace
import unittest

import torch
from torch import nn

from training.reuse.decode import decode_head
from training.reuse.vocabulary import (dspark_grid, history, summarize, top16, vocabularies)


class TestVocabulary(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1212)
        first = nn.Embedding(79, 8)
        second = nn.Linear(8, 79, bias=False)
        self.head = SimpleNamespace(markov_head_type="vanilla", markov_w1=first, markov_w2=second,
                                    compute_step_bias=lambda x, h: second(first(x)))

    def test_logits_after_anchor_never_become_candidates(self):
        seq = torch.randint(0, 79, (31,))
        prior = torch.randint(0, 79, (26, 16))
        order = torch.arange(20)
        a = dict(vocabularies(order, seq, 4, prior, sizes=(16,)))
        seq[13:] = 78
        prior[9:] = 78
        b = dict(vocabularies(order, seq, 4, prior, sizes=(16,)))
        for key in ("context", "verified"):
            self.assertTrue(torch.equal(a[key,16][8], b[key,16][8]))
        ids, top = history(seq, 4, prior, 12)
        self.assertTrue(torch.equal(ids, seq[:13]))
        self.assertTrue(torch.equal(top, prior[:9].flatten()))
        self.assertTrue(torch.equal(b["verified",16][8],
                                    torch.cat([order[:16], ids, top]).unique(sorted=True)))

    def test_bounded_history(self):
        x = torch.arange(1536)
        y = torch.arange(900*16).reshape(900,16)
        tokens, guesses = history(x, 400, y, 1000)
        self.assertEqual(tokens.tolist(), list(range(489, 1001)))
        self.assertTrue(torch.equal(guesses, y[569:601].flatten()))
        with self.assertRaises(ValueError):
            history(x,400,y,399)

    def test_smallest_id_at_ties(self):
        x = torch.randint(-2, 2, (30,7,71)).float()
        expected = x.argsort(dim=-1, stable=True, descending=True)[...,:16].sort(-1).values
        self.assertTrue(torch.equal(expected, top16(x)))
        with self.assertRaises(ValueError):
            top16(x[:,:,:15])

    def test_recursive_agreement_in_reduced_set(self):
        raw = torch.randn(12, 11, 79)
        anchor = torch.randint(0, 79, (12,))
        h = self.head
        model = SimpleNamespace(markov_head=h)
        full = dspark_grid(h, raw, anchor, None)
        self.assertTrue(torch.equal(full.chain(), decode_head(model,raw,anchor)))
        parts = [torch.randperm(79)[:20+i].sort().values for i in range(12)]
        mask = torch.zeros((12,79), dtype=torch.bool)
        for i, row in enumerate(parts):
            mask[i,row] = True
        grid = dspark_grid(h,raw,anchor,parts)
        gold = decode_head(model, raw.masked_fill(~mask[:,None], -torch.inf), anchor)
        self.assertTrue(torch.equal(gold,grid.chain()))
        self.assertTrue(mask[:,None].expand(-1,11,-1).gather(-1,grid.candidates).all())
        result = summarize(grid,anchor.tolist()+[3],parts)
        self.assertEqual(result["sum_vocab"],sum(map(len,parts)))
        self.assertTrue(1 <= result["tree31"] <= 12)
