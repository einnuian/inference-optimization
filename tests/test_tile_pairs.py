import json
import math
import random
import unittest

from training.reuse.tile_pairs import schedule, summarize


class TestTilePairs(unittest.TestCase):
    def test_balanced_crossover(self):
        arms = ("baseline", "interleaved")
        for groups, repeats in [(1, 2), (5, 6), (8, 4)]:
            rows = list(schedule(groups, repeats))
            self.assertEqual(len(rows), groups * repeats)
            by_key = {(rep, g): order for rep, g, order in rows}
            for rep in range(repeats):
                orders = [by_key[rep, g] for g in range(groups)]
                for order in orders:
                    self.assertIn(order, (arms, arms[::-1]))
                self.assertLessEqual(abs(orders.count(arms) - orders.count(arms[::-1])), 1)
            for g in range(groups):
                for rep in range(0, repeats, 2):
                    self.assertEqual(by_key[rep, g], by_key[rep + 1, g][::-1])

    def test_bad_schedule(self):
        for args in [(0, 2), (-1, 2), (True, 2), (2.0, 2), (2, 0), (2, -2), (2, 3), (2, 2.0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                list(schedule(*args))

    def test_ratio_of_totals_and_paired_percentiles(self):
        result = summarize([(2, 1), (9, 9)])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), dict(
            n_pairs=2, baseline_ms=5.5, interleaved_ms=5, speedup=1.1, speedup_ci95=[1, 2]
        ))

    def test_resampling_keeps_quartets_together(self):
        result = summarize([(2, 1), (20, 10), (8, 4)])
        self.assertEqual(result["speedup_ci95"], [2, 2])

    def test_single_quartet_pilot(self):
        result = summarize([(5, 10)])
        self.assertEqual(result["speedup"], 0.5)
        self.assertIsNone(result["speedup_ci95"])

    def test_reproducible_local_randomness(self):
        pairs = [(g + 3, g + 1) for g in range(16)]
        before = random.getstate()
        self.assertEqual(summarize(pairs), summarize(pairs))
        self.assertEqual(list(schedule(16, 4)), list(schedule(16, 4)))
        self.assertEqual(random.getstate(), before)

    def test_bad_timings(self):
        for pairs in (None, [], [None], [(1,)], [(1, 2, 3)], [(1, 0)], [(-1, 2)],
                      [(1, True)], [(False, 1)], [(1, "2")], [(1, math.nan)],
                      [(math.inf, 2)], [(1e308, 1e-308)]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                summarize(pairs)
