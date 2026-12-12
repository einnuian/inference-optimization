import unittest

import torch

from training.reuse.frontier_study import measure


class TestFrontierStudy(unittest.TestCase):
    def test_fixed_replay_with_known_answer(self):
        n = 33
        scores = torch.zeros(n, 15, 16, 16)
        scores[:, :, :, 3] = 12.
        target = torch.full((n, 15), 3)
        chain = [min(n-i, 16) for i in range(n)]
        rows = measure(dict(scores=scores, target=target, chain=chain))
        self.assertEqual([r["method"] for r in rows],
                         ["chain", "lane-oracle", "heap", "single", "double", "once", "twice"])
        for r in rows:
            self.assertEqual(r["rounds"], 3)
            self.assertEqual(r["advances"], sum(chain))
            self.assertEqual((r["shorter"], r["longer"]), (0, 0))
            if r["certified"] != "":
                self.assertEqual(r["certified"], n)
                self.assertEqual(r["certified_visits"], 3)
        target[1, 2] = 2
        with self.assertRaises(ValueError):
            measure(dict(scores=scores, target=target, chain=chain))

    def test_missing_lane_and_early_stop(self):
        scores = torch.zeros(4, 15, 16, 16)
        target = torch.full((4, 15), -1)
        rows = measure(dict(scores=scores, target=target, chain=[1]*4))
        for r in rows:
            self.assertEqual(r["rounds"], 4)
            self.assertEqual(r["advances"], 4)
        self.assertEqual(rows[3]["certified"], 0)
        self.assertEqual(rows[5]["certified"], 4)
