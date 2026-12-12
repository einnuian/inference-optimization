import unittest
from types import SimpleNamespace

import torch

from training.reuse.grid import TableReader, label
from training.reuse.spine import select_reference


class TestGrid(unittest.TestCase):
    def test_label_never_matches_absent_or_padding(self):
        choices = torch.tensor([[1, 8], [1, 9], [5, 8]])
        self.assertEqual(label(choices, [8, 5]).tolist(), [1, -1, -1])
        self.assertEqual(label(choices, [1, 1, 5, 8]).tolist(), [0, 0, 0])
        with self.assertRaises(ValueError):
            label(torch.tensor([[1, 1]]), [1])

    def test_stored_scores_retain_chain(self):
        torch.manual_seed(83)
        w = SimpleNamespace(write_layer=None, norm=torch.randn(5), head=torch.randn(44, 5), tg=torch.randn(44, 4),
                            tsv=torch.randn(44, 8), bias=torch.randn(4))
        stash = torch.randn(16, 5), torch.rand(16), torch.randn(16, 12)
        ids = torch.tensor([[12]+[13]*15])
        f = TableReader(w)
        x = f.select(torch.randn(15, 44), stash, ids)
        y = select_reference(stash, w.norm, f.candidates, ids, w.head, w.tg, w.tsv, w.bias)
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(f.scores.shape, (15, 16, 16))
        self.assertTrue((f.scores.amax(-1) == 0).all())
        lane = 0
        for slot, token in enumerate(y[0].tolist()):
            lane = int(f.scores[slot, lane].argmax())
            self.assertEqual(int(f.candidates[slot, lane]), token)
