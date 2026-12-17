"""Check random-order projections against scheduling each arrival independently."""
from itertools import permutations
from unittest import TestCase

import numpy as np

from training.reuse.admission import schedule
from training.reuse.admission_order import counts, orders


class OrderProjection(TestCase):
    def test_pair_expectation_and_final_completion(self):
        for work in ([1, 4], [5, 1, 2, 2], [1, 7, 3, 9, 4, 8]):
            idx = np.asarray(list(permutations(range(len(work)))))
            mean, pairs, refill = counts(work, idx)
            self.assertAlmostEqual(mean, pairs.mean())
            for order, p, r in zip(idx, pairs, refill, strict=True):
                observed = [work[i] for i in order]
                for mode, expected in ((False, p), (True, r)):
                    self.assertEqual(max(e for _, _, e in schedule(observed, mode)), expected)

    def test_complete_orders_and_exhaustive_small_set(self):
        idx = orders(8)
        self.assertEqual(idx.shape, (40320, 8))
        self.assertEqual(len(np.unique(idx, axis=0)), 40320)
        for a in ([0, 0], [1, 2], [0], [0, -1], [0., 1.]):
            with self.assertRaises(ValueError):
                counts([3, 4], np.asarray([a]))
        with self.assertRaises(ValueError):
            counts([3], np.asarray([[0]]))
        with self.assertRaises(ValueError):
            orders(24)
