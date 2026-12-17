from types import SimpleNamespace
import unittest

import torch

from training.reuse.peagle import MASK, PEagleDraft, TAPS, pack


class PEagle(unittest.TestCase):
    def test_prefix_pairs_and_causal_mask(self):
        pos = torch.arange(28)[None]
        tokens = pos+100
        hidden = torch.arange(12).reshape(1, 4, 3)
        mask = torch.tensor([[[-1, -2, -3]]])
        ids, memory, coords, seen = pack(tokens, hidden, mask, 2, 6, pos)
        self.assertEqual(ids.tolist(), [[103, 104, 105, 106]+[MASK]*6])
        self.assertEqual(coords.tolist(), [list(range(2, 12))])
        self.assertTrue(torch.equal(memory[:, :4], hidden))
        self.assertTrue(torch.equal(memory[:, 4:], mask.expand(1, 6, 3)))
        self.assertTrue(torch.equal(seen[0, 0], torch.ones(12, 12, dtype=torch.bool).tril()[2:]))
        tokens[:, 7:] = 200
        self.assertTrue(torch.equal(pack(tokens, hidden, mask, 2, 6, pos)[0], ids))
        with self.assertRaises(ValueError):
            pack(tokens, hidden, mask, 3, 6, pos)

    def test_hidden_state_indices_and_crop(self):
        draft = PEagleDraft(None)
        states = tuple(torch.full((1, 8, 1), i) for i in range(37))
        draft.collect(SimpleNamespace(hidden_states=states), 3)
        self.assertEqual(draft.features.tolist(), [[list(TAPS)]*3])
