import unittest

import torch

from training.reuse.movements import compare, movement


class TestMovements(unittest.TestCase):
    def test_do_not_count_final_or_skipped_anchors(self):
        a = torch.tensor([[1, 0, 1, 0, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0],
                          [1, 0, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
        b = a.clone()
        b[0] = torch.tensor([1, 1, 0, 0, 1], dtype=torch.bool)
        r = movement([3, 1, 2, 2, 1], a, b)
        self.assertEqual(r, dict(rounds=2, updates=1, gathered=3, changed_rows=2,
                                 side_updates=1, side_rows=1))
        with self.assertRaises(ValueError):
            movement([1, 1, 2, 2, 1], a, b)

    def test_main_path_never_moves(self):
        n = 40
        scores = torch.zeros(n, 15, 16, 16)
        scores[:, :, :, 0] = 40.
        data = dict(scores=scores, target=torch.zeros(n, 15, dtype=torch.long),
                    chain=[min(n-i, 16) for i in range(n)])
        result = list(compare(data, sweep=True))
        self.assertEqual(len(result), 8)
        for row in result:
            self.assertEqual(row["side_rows"], 0)
            self.assertEqual(row["rounds"], (n+min(row["nodes"], 15))//min(row["nodes"]+1, 16))
        data["chain"][1] = 2
        with self.assertRaises(ValueError):
            list(compare(data))
