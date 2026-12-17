"""Enumerate legal substitutions independently of the suffix recurrence."""
from itertools import combinations, product
import unittest

import torch

from training.reuse.leaf_value import Move, differences, measure, paths, possible, suffix, table_moves


def brute(tree, truth, room, limit, width=2):
    def response(nodes):
        hits = 0
        while hits < min(len(truth), room) and truth[:hits+1] in nodes:
            hits += 1
        return min(hits+1, room)
    out = {response(tree)}
    leaves = [p for p in tree if not any(q[:-1] == p for q in tree)]
    for p in leaves[-limit:]:
        retained = set(tree)-{p}
        for q in retained | {()}:
            for lane in range(width):
                new = q+(lane,)
                if len(new) <= len(truth) and new not in tree:
                    out.add(response(retained | {new}))
    return out


class LeafValue(unittest.TestCase):
    def test_exhaustive_two_level_trees_with_cutoffs_and_absent_targets(self):
        pool = [(a,) for a in range(2)] + list(product(range(2), repeat=2))
        for n in range(1, len(pool)+1):
            for tree in combinations(pool, n):
                if any(p[:-1] and p[:-1] not in tree for p in tree):
                    continue
                for truth in product(range(-1, 2), repeat=2):
                    for room, limit in product(range(1, 4), (1, 2, 4)):
                        m = possible(tree, truth, room, limit, 2)
                        self.assertEqual(set(m.options()), brute(tree, truth, room, limit))

    def test_one_more_match_can_increase_the_remaining_cost(self):
        moves = [Move(1, True, False), Move(4, False, False), Move(1, False, False),
                 Move(1, False, False), Move(1, False, False)]
        self.assertEqual(list(differences(moves)), [(0, 1, -2)])
        self.assertEqual(suffix(moves, [9, 2, 3, 4, 5]), [11, 2, 12, 9, 5, 0])
        self.assertEqual(list(differences(moves, [9, 2, 3, 4, 5])), [(0, 1, -10)])
        self.assertEqual(measure(moves)["oracle"], 2)
        self.assertEqual(measure(moves)["longest"], 4)

    def test_same_state_rejoins_at_zero_value(self):
        moves = [Move(1, True, False), Move(2, False, False), Move(1, False, False)]
        self.assertEqual(list(differences(moves)), [(0, 1, 0)])
        self.assertEqual(suffix([], []), [0])
        with self.assertRaises(ValueError):
            suffix([Move(1, True, False)])
        with self.assertRaises(ValueError):
            suffix(moves, [0, 1, 2])
        with self.assertRaises(ValueError):
            paths([0, 0], [0, 0])

    def test_mask_accounting_and_monotone_feasibility(self):
        torch.manual_seed(15)
        table = dict(scores=torch.randn(36, 7, 16, 16), target=torch.randint(-1, 16, (36, 7)))
        groups = table_moves(table)
        for a, b in ((1, 8), (8, 31)):
            for x, y in zip(groups[a], groups[b], strict=True):
                self.assertEqual(x.step, y.step)
                self.assertTrue(set(x.options()) <= set(y.options()))
            self.assertLessEqual(measure(groups[b])["oracle"], measure(groups[a])["oracle"])
