"""Verify depth-only gains against enumeration, including cases that overshoot."""
from functools import lru_cache
from random import Random
import unittest

import torch

from training.reuse.depth_effects import DEPTHS, advance, contrasts, explain, extension_bound
from training.reuse.extension import visits


class DepthEffects(unittest.TestCase):
    def test_bound_matches_explicit_continuations(self):
        rng = Random(32)
        for d in (7, 15, 23):
            for _ in range(30):
                n = rng.randint(15, 59)
                work = [min(n-i, d+1 if rng.random() < .5 else rng.randint(1, d)) for i in range(n)]
                @lru_cache(None)
                def rollout(i):
                    if i == n:
                        return 0
                    jump = work[i]
                    tail = range(min(8, n-i-jump)+1) if jump == d+1 else (0,)
                    return 1 + min(rollout(i+jump+k) for k in tail)
                result = extension_bound(work, d, d+8)
                self.assertEqual(result["ideal"], rollout(0))
                self.assertEqual(result["calls"], len(visits(work)))
        for bad in ([], [2], [0], [9]*10):
            with self.assertRaises(ValueError):
                extension_bound(bad, 7, 15)

    def test_extension_only_on_a_saturated_nonterminal_step(self):
        work = [7]*17+[6, 5, 4, 3, 2, 1]
        self.assertEqual(extension_bound(work, 7, 15)["ideal"], 4)
        work[0], work[12] = 8, 8
        for i in range(16, len(work)):
            work[i] = 1
        result = extension_bound(work, 7, 15)
        self.assertEqual(result["ideal"], 2)
        self.assertGreater(result["full_tail"], result["ideal"])
        self.assertEqual(extension_bound([8, 7, 6, 5, 4, 3, 2, 1], 7, 15)["extendible"], 0)

    def test_progress_and_accounting(self):
        n = 52
        scores = torch.zeros(n, 31, 16, 16)
        scores[..., 3] = 50
        truth = torch.full((n, 31), 3)
        work = {d: advance(scores[:, :d], truth[:, :d]) for d in DEPTHS}
        pairs = list(contrasts(work))
        self.assertEqual(len(pairs), 21)
        for a, b, d, e in pairs:
            self.assertEqual(e.start-e.end, e.gained-e.lost)
            self.assertEqual(e.advanced+e.shorter+e.unchanged, e.end)
            self.assertEqual(e.lost, 0)
        work[15]["chain"][0] = 1
        with self.assertRaises(ValueError):
            list(contrasts(work))
        with self.assertRaises(ValueError):
            advance(scores[:, :11], truth[:, :11])

    def test_an_extra_match_can_increase_the_remaining_work(self):
        e = explain([1, 3, 1, 1], [2, 3, 1, 1], 1)
        self.assertEqual((e.advanced, e.lost, e.gained), (1, 1, 0))
        self.assertEqual((e.start, e.end), (2, 3))
        with self.assertRaises(ValueError):
            explain([2, 1], [1], 1)
