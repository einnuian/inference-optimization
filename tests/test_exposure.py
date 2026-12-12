import unittest

from training.refresh_warmup import sample_cuts
from training.reuse.exposure import choose, twins
from training.reuse.train import ANCHORS, SEED


class Exposure(unittest.TestCase):
    def test_direct_training_membership(self):
        examples = 0
        for cursor in range(120):
            pair = twins(1312, cursor)
            if pair is None:
                continue
            examples += 1
            a, b = pair
            trained = sample_cuts(1312, ANCHORS, SEED, cursor)
            self.assertEqual(a, trained[0])
            self.assertNotIn(b, trained)
            self.assertTrue(max(pair) <= 1312-7)
            self.assertGreaterEqual(min(abs(b-i) for i in trained), 7)
            self.assertGreaterEqual(min(abs(a-i) for i in trained[1:]), 7)
        self.assertGreater(examples, 10)
        self.assertIsNone(twins(34, 3))

    def test_disjoint_early_groups_and_reproducible_pairs(self):
        source = [dict(group_id=i//2, completion_ids=range(1776)) for i in range(200)]
        order = list(range(len(source)))
        pairs, eligible = choose(source, order, first=17, n=9)
        self.assertEqual(choose(source, order, first=17, n=9), (pairs, eligible))
        all_cases, count = choose(source, order, first=17)
        self.assertEqual(count, len(all_cases))
        self.assertEqual(count, eligible)
        self.assertTrue(set(pairs).issubset(all_cases))
        ids = [source[i]["group_id"] for _, i, _, _ in pairs]
        self.assertEqual(len(set(ids)), len(pairs))
        self.assertGreaterEqual(min(ids), 9)
        with self.assertRaises(ValueError):
            choose(source, order+[1], first=17, n=1)
        with self.assertRaises(ValueError):
            choose(source, order, first=17, n=500)
