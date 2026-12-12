import unittest

import torch

from training.reuse.one_round import MODES, allowed, ranked, walk
from training.reuse.offpath import candidates


class TestOneRound(unittest.TestCase):
    def test_rank_and_boundary_ties(self):
        x = torch.zeros(2, 38)
        x[0, 37] = x[0, 18] = 2
        x[1, 17] = 1
        self.assertEqual(ranked(x).tolist(), [[18, 37, *range(14)], [17, *range(15)]])

    def test_paths_and_rejected_ids_have_bounded_lifetimes(self):
        core = torch.arange(32)
        tokens = torch.arange(40, 605)
        prior = torch.arange(700, 700 + 50 * 16).view(50, 16)
        fork = torch.arange(1700, 1700 + 13 * 16).view(13, 16)
        expected = torch.cat([core, tokens[-512:]])
        for mode, (k, use, history) in MODES.items():
            keep = allowed(core, tokens, prior, 3, fork, mode)
            parts = [expected, prior[-(32 if history else 3):, :k].flatten()]
            if use:
                parts.append(fork[:, :k].flatten())
            self.assertEqual(keep.tolist(), torch.cat(parts).tolist())
        x = allowed(core, tokens, prior, 3, fork, "history16")
        control = candidates(core, tokens[-512:], prior, fork[:11], "rejected")
        self.assertTrue(torch.equal(x, torch.cat([control, fork[11:].flatten()])))
        with self.assertRaises(ValueError):
            allowed(core, tokens, prior, 4, fork, "round16")

    def test_reference_scores_become_visible_only_after_commit(self):
        seq = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])
        prior = torch.arange(100, 180).view(5, 16)
        core = torch.tensor([9, 10, 24])
        previous = []
        def rejected(start, bad):
            self.assertEqual(start, 3)
            self.assertEqual(bad.tolist(), [24, 10])
            return torch.arange(300, 332).view(2, 16)
        def choose(i, keep):
            previous.append(i)
            self.assertIn(100 + 16*i, keep)
            self.assertNotIn(100 + 16*(i+1), keep)
            self.assertEqual(300 in keep, i == 1)
            return torch.tensor([9, 10] if i == 1 else [24, 10])
        counts = walk(seq, 2, prior, core, "round1", choose, rejected)
        self.assertEqual(previous, [0, 1, 4])
        self.assertEqual(counts["rounds"], 3)
        with self.assertRaises(ValueError):
            walk(seq, 2, prior, core, "round4", lambda *a: torch.tensor([99]), rejected)
