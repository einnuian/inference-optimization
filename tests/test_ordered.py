import unittest
import torch

from training.reuse.order_check import sample_paths
from training.reuse.static import ancestry


class OrderedTests(unittest.TestCase):
    def test_mask_recovers_every_parent_at_the_right_logical_position(self):
        for n in (1, 3, 8, 12, 16, 32, 48, 64):
            for start in (1, 58, 63, 64, 253, 999, 1536-n):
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

    def test_first_operator_by_layer_and_row(self):
        from training.reuse.isolate import first_changed
        a = torch.ones(1, 3, 5)
        b = a.clone()
        b[0, 2, 3] += .5
        left = {(0, "same"): a, (1, "norm"): a, (1, "output"): b}
        right = {(0, "same"): a, (1, "norm"): b, (1, "output"): a}
        self.assertTrue(first_changed(left, left)["identical"])
        d = first_changed(left, right)
        self.assertEqual((d["layer"], d["operation"], d["by_row"]), (1, "norm", [0, 0, 1]))
        with self.assertRaises(ValueError):
            first_changed(left, {})

    def test_chain_scratch_rows_do_not_count_as_history(self):
        slots = torch.arange(61, 77)
        mask = torch.arange(100)[None] <= slots[:, None]
        route = ancestry(slots, mask)
        for i in range(16):
            self.assertEqual(route[i, :i+1].tolist(), slots[:i+1].tolist())
            self.assertTrue((route[i, i+1:] == 100).all())
