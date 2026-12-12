import unittest

import torch

from training.reuse.depth import compare
from training.reuse.mtp_tree import Grid


class DepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261212)

    def grid(self, d, n=18):
        cand = torch.arange(4)[None, None].expand(n, d, -1)
        scores = torch.randn(n, d, 4, 4)
        return Grid(cand, scores)

    def test_protected_chain_and_coverage(self):
        for d in (7, 11, 15):
            grid = self.grid(d)
            dense = grid.chain()
            answer = [0] + dense[0].tolist() + [1]*(18-d)
            rows, tables = compare(grid, answer, dense, "recursive")
            self.assertEqual(tables["chain"][0], d+1)
            for row in rows:
                self.assertEqual(row["dense_matches"], 18)
                if row["method"].endswith(f"keep{d}"):
                    self.assertEqual(row["worsened"], 0)
                self.assertLessEqual(row["past_core"], row["rounds"])

    def test_changed_recursive_or_missing_rows_fail(self):
        grid = self.grid(11)
        with self.assertRaises(ValueError):
            compare(grid, [3]*19, grid.chain()+1, "recursive")
        with self.assertRaises(ValueError):
            compare(grid, [3]*18, grid.chain(), "parallel")
        rows, _ = compare(grid, [3]*19, grid.chain()+1, "parallel")
        self.assertEqual(rows[0]["dense_matches"], 0)

    def test_tail_queries_cannot_change_core_or_read_labels(self):
        from training.reuse.extension import view
        starts = torch.tensor([2, 8, 17])
        for d in (7, 11, 15):
            pos, mask = view(starts, 20, d, "stair")
            for i, start in enumerate(starts):
                for j in range(d):
                    q = i*d+j
                    self.assertEqual(int(pos[0,q]), int(start)+j)
                    expected = list(range(int(start))) + list(range(20+i*d, 20+i*d+max(7,j+1)))
                    self.assertEqual(mask[0,0,q].nonzero().flatten().tolist(), expected)
