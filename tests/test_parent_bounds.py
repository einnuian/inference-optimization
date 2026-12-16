"""Test independence of the parent screen and its chain and tree limits."""
from collections import Counter
import unittest

import torch

from test_committed_grid import toy
from training.reuse.committed_grid import table
from training.reuse.parent_bounds import PER_SHARD, SHARDS, TRAIN, bounds, screen, selection


class Screen(unittest.TestCase):
    def test_inputs(self):
        rows = [dict(split="train" if i < TRAIN else "validation", prompt=str(i)) for i in range(640)]
        parts = [selection(dict(rows=rows), s) for s in range(SHARDS)]
        ids = [i for g in parts for i in g]
        self.assertEqual(len(set(ids)), PER_SHARD*SHARDS)
        self.assertTrue(max(ids) < TRAIN)
        self.assertEqual(parts[1], selection(dict(rows=rows), 1))
        rows[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            selection(dict(rows=rows), 0)

    def test_paths(self):
        draft = toy()
        x = torch.randn(4, 24, 16)
        y = [20]+draft.head(x[-1, 4:]).argmax(-1).tolist()
        t, checks = table(draft, 4, x, y)
        s = screen(t, len(y), checks)
        seen = bounds(dict(steps=s, length=len(y), checks=checks))
        self.assertEqual(seen["global"]["calls"], checks["direct_calls"])
        for v in seen.values():
            self.assertLessEqual(v["ideal"], v["full_tail"])
        with self.assertRaises(ValueError):
            bounds(dict(steps=s, length=len(y)-1, checks=checks))
        checks["teacher_single_changes"] = 1
        with self.assertRaises(ValueError):
            screen(t, len(y), checks)
        empty = screen({}, 1, Counter())
        self.assertEqual(bounds(dict(steps=empty, length=1, checks={}))["chain"]["calls"], 0)
