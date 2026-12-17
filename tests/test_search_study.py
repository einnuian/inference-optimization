import itertools
import unittest

import torch
from training.reuse.best import audit, layout, reference
from training.reuse.fork import pack
from training.reuse.frontier import certificate
from training.reuse.search_study import study
from training.reuse.tree_replay import best_first


def runs(parents, seq):
    prev = [0]*len(seq)
    for i in seq[1:]:
        u = parents[i-1]
        if seq.index(u) >= seq.index(i):
            return len(seq)+1
        prev[i] = prev[u]+int(seq.index(i) != seq.index(u)+1)
    return max(prev)+1


class TestSearch(unittest.TestCase):
    def test_against_independent_heap(self):
        torch.manual_seed(43)
        for d, width in ((7, 7), (7, 15), (15, 15), (15, 31),
                         (23, 47), (23, 63), (31, 47), (31, 63)):
            x = torch.randn(3, d, 16, 16, dtype=torch.float64).log_softmax(-1)
            p = reference(x, width)
            for i, val in enumerate(x.tolist()):
                seq = [()]
                for j in range(width):
                    prev = int(p.parent[i, j])
                    self.assertLessEqual(prev, j)
                    path = seq[prev]+(int(p.lane[i, j]),)
                    self.assertEqual(int(p.depth[i, j]), len(path))
                    self.assertEqual(tuple(p.lane[i][p.visible[i, j]].tolist()), path)
                    seq.append(path)
                self.assertEqual(seq[1:], best_first(val, width))
            self.assertTrue(certificate(p, x).optimal().all())

    def test_exact_ties_and_hard_stop_at_last_depth(self):
        x = torch.zeros(2, 7, 16, 16)
        x[1, :, :, 3] = 1e4
        x = x.log_softmax(-1)
        a = reference(x, 31)
        self.assertEqual(a.lane[0, :16].tolist(), list(range(16)))
        self.assertEqual(a.parent[0, :16].tolist(), [0]*16)
        self.assertEqual(a.depth[1, :7].tolist(), list(range(1, 8)))
        self.assertEqual(a.depth.max(), 7)
        audit(a, x)
        with self.assertRaises(ValueError):
            audit(pack(x, rows=15), x)
        with self.assertRaises(ValueError):
            reference(torch.ones_like(x))

    def test_each_larger_tree_preserves_every_earlier_edge_and_high_bit(self):
        x = torch.zeros(3, 31, 16, 16)
        x[1, :, :, 3] = 1e4
        x[2] = torch.randn(x[2].shape, generator=torch.Generator().manual_seed(42))*5
        x = x.log_softmax(-1)
        full = reference(x, 63)
        self.assertTrue(full.visible[:, -1, 62].all())
        self.assertTrue((full.parent > 31).any())
        for n in (31, 47):
            part = reference(x, n)
            for attr in ("depth", "parent", "lane"):
                self.assertTrue(torch.equal(getattr(part, attr), getattr(full, attr)[:, :n]))
            self.assertTrue(torch.equal(part.visible, full.visible[:, :n, :n]))
            self.assertFalse(full.visible[:, :n, n:].any())
        with self.assertRaises(ValueError):
            reference(x, 64)

    def test_optimal_runs_by_exhaustion(self):
        for parents in itertools.product(*[range(i) for i in range(1, 6)]):
            k, seq = layout(parents)
            best = min(runs(parents, (0,)+p) for p in itertools.permutations(range(1, 6)))
            self.assertEqual(runs(parents, seq), k)
            self.assertEqual(k, best)
        self.assertEqual(layout([0, 0, 1, 1, 2, 2])[0], 3)
        with self.assertRaises(ValueError):
            layout([1])

    def test_actual_visited_rows(self):
        x = torch.randn(65, 15, 16, 16)
        labels = torch.randint(-1, 16, (65, 15))
        result = study(x, labels, 15)
        self.assertEqual(result["starts"], 65)
        self.assertEqual(result["updates"], result["best_rounds"]-1)
        self.assertGreaterEqual(result["max_runs"], 1)
        self.assertLessEqual(result["layout_updates"], result["updates"])
        self.assertGreaterEqual(result["layout_dirty"], result["layout_updates"])
