from itertools import combinations
import unittest
from training.anchor_exposure import expected_positions, exposure


class PositionTests(unittest.TestCase):
    def test_expectation_matches_all_anchor_subsets(self):
        for m in range(1, 11):
            for cap in (1, 3, 512):
                n, result = expected_positions(m, cap, 7)
                sets = list(combinations(range(1, m + 1), n))
                exact = sum(sum(min(r, 7) for r in positions) for positions in sets) / len(sets)
                self.assertAlmostEqual(result, exact)

    def test_native_first_token_and_partial_blocks(self):
        out = exposure({1: 2, 513: 1}, [1, 512])
        self.assertEqual(out["native_ds_active_anchors"], 512)
        self.assertEqual(out["native_ds_expected_scored_rows"], 3563)
        self.assertEqual(out["teacher_forced_refresh_by_cap"][512]["anchors"], 514)
        self.assertEqual(out["joint_by_cap"][1]["max_scored_rows_before_eos_or_context_caps"], 84)
