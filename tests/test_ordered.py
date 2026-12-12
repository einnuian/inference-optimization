import unittest
import torch

from training.reuse.order_check import sample_paths
from training.reuse.static import ancestry


class OrderedTests(unittest.TestCase):
    def test_mask_recovers_every_parent_at_the_right_logical_position(self):
        for start in (1, 58, 253, 999, 1520):
            for n in (1, 3, 8, 12, 16):
                view, positions, slots = sample_paths(start, n, "cpu")
                visible = (torch.arange(1536)[None] < start).expand(n, -1).clone()
                visible.index_copy_(1, slots, view)
                route = ancestry(slots, visible)
                for j in range(n):
                    path = [start+j]
                    parent = j
                    while parent:
                        parent = (parent-1)//2
                        path.append(start+parent)
                    self.assertEqual(int(positions[j]), start+len(path)-1)
                    self.assertEqual(route[j, :len(path)].tolist(), path[::-1])
                    self.assertTrue((route[j, len(path):] == 1536).all())

    def test_chain_scratch_rows_do_not_count_as_history(self):
        slots = torch.arange(61, 77)
        mask = torch.arange(100)[None] <= slots[:, None]
        route = ancestry(slots, mask)
        for i in range(16):
            self.assertEqual(route[i, :i+1].tolist(), slots[:i+1].tolist())
            self.assertTrue((route[i, i+1:] == 100).all())
