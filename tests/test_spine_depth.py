"""Check depth isolation, the oracle and first-order paths using two independent searches."""
import unittest

import torch

from training.reuse.rivals import block_visibility
from training.reuse.spine_depth import advances, compare, describe, extension_limit
from training.reuse.tree_replay import heap_steps


class TestDepth(unittest.TestCase):
    def test_original_query_positions(self):
        for start in (1, 6, 44):
            slots = torch.arange(start+32)[None]
            rows = block_visibility(slots, start, 32)
            self.assertTrue(torch.equal(rows[:, :, :16, :start+16], block_visibility(slots, start, 16)))
            self.assertFalse(rows[:, :, :16, start+16:].any())
            self.assertEqual(rows[0, 0].sum(1).tolist(), list(range(start+1, start+33)))

    def test_long_chain_and_stop(self):
        s = torch.full((4, 31, 16, 16), -100.)
        s[:, :, :, 3] = 0
        y = torch.full((4, 31), 3)
        y[1, 16] = -1
        y[2, 8] = -1
        left = torch.tensor([36, 35, 34, 4])
        for d in (15, 23, 31):
            gains = advances(s, y, left, d)
            for v in gains.values():
                self.assertEqual(v, [d+1, min(17, d+1), 9, 4])
        before = advances(s, y, left, 15)
        s[:, 15:] = torch.randn_like(s[:, 15:])
        self.assertEqual(advances(s, y, left, 15), before)

    def test_independent_priority_queue(self):
        torch.manual_seed(413)
        n = 13
        x = 6*torch.randn(n, 31, 16, 16)
        y = torch.randint(0, 16, (n, 31))
        # Give the reference a nonuniform mix of short and long matches.
        for j in range(9):
            k = 0
            for i in range(j+1):
                k = int(x[j, i, k].argmax())
                y[j, i] = k
        for d in (15, 23, 31):
            gains = advances(x, y, torch.arange(n, 0, -1), d)
            for t in (1, 2):
                self.assertEqual(gains[f"tree-t{t}"], heap_steps(x[:, :d], y[:, :d], 31, t))

    def test_oracle_can_choose_a_shorter_tail(self):
        gains = [16]+[1]*16+[5, 1, 1, 1, 1]
        self.assertEqual(extension_limit(gains, 0), 3)
        self.assertEqual(extension_limit(gains, 3), 2)
        self.assertEqual(extension_limit(gains, 6), 1)
        for bad in ([], [16], [0], [-1], [3, 1]):
            with self.assertRaises(ValueError):
                extension_limit(bad, 8)
        data = {k+"/"+m: gains for k in ("original", "cut15", "cut23", "full31")
                for m in ("chain", "tree-t1", "tree-t2")}
        info = describe(data)
        self.assertEqual(info["tree-t2"]["checks"], [3, 3, 3, 3])
        self.assertEqual(info["chain"]["eligible"], 1)
        self.assertEqual(info["tree-t1"]["oracle"], [1, 1])

    def test_single_path_can_change_its_future_starts(self):
        data = {"a": [2, 1, 1, 2, 1, 1], "b": [3, 1, 1, 1, 2, 1]}
        info = compare(data, "a", "b")
        self.assertEqual((info["original"], info["extended"], info["shared"]), (4, 3, 2))
        self.assertEqual((info["gains"], info["losses"]), (1, 1))
        with self.assertRaises(ValueError):
            compare(dict(data, b=[1]), "a", "b")

    def test_invalid_reference(self):
        x = torch.zeros(3, 15, 16, 16)
        y = torch.zeros(3, 15, dtype=torch.long)
        for d, labels in [(31, y), (15, y-2), (15, y+16), (11, y)]:
            with self.assertRaises(ValueError):
                advances(x, labels, torch.tensor([3, 2, 1]), d)
