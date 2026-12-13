"""Check hindsight bounds independently of the greedy traversal."""
from itertools import product
from unittest import TestCase

import torch

from training.reuse.ranking_bounds import count, minimum


class TestRankingBounds(TestCase):
    def test_can_reject_a_correct_token_to_reach_a_better_start(self):
        # Starting at one permits a jump to the end. Starting at two needs two checks.
        steps = [(2,), (3,), (1,), (1,)]
        self.assertEqual(minimum(steps), 3)
        self.assertEqual(minimum(steps, allow_stop=True), 2)
        self.assertEqual(minimum([(2, 1), (1, 3), (1, 1), (1, 1)]), 2)

    def test_exhaustive_short_paths(self):
        for a in product(range(1, 5), range(1, 4), range(1, 3), [1]):
            for b in product(range(1, 5), range(1, 4), range(1, 3), [1]):
                table = list(zip(a, b))
                for stop in (True, False):
                    reachable = {0}
                    n = 0
                    while 4 not in reachable:
                        n += 1
                        reachable = {i+k for i in reachable for k in (
                            range(1, max(table[i])+1) if stop else table[i])}
                    self.assertEqual(minimum(table, allow_stop=stop), n)

    def test_impossible_routes_fail(self):
        for steps in ([], [()], [(0,)], [(1,), (2,)], [(1.,)], [(1, 1), (1,)]):
            with self.assertRaises(ValueError):
                minimum(steps)

    def test_missing_lane_stops_extension(self):
        x = torch.zeros(9, 7, 16, 16)
        x[..., 2] = 50
        y = torch.full((9, 7), 2)
        y[:, 1] = -1
        table = dict(scores=x, target=y, chain=[2]*8+[1])
        result = count(table)
        self.assertEqual(result["choose_shortlist"], 5)
        self.assertEqual(result["perfect_depth"], 2)
        self.assertEqual(result["original"], 5)
        for change in (dict(chain=[1]*9), dict(target=y+16)):
            with self.assertRaises(ValueError):
                count(table | change)
