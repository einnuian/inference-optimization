"""Recompute work and compare the two-slot result against the earlier scheduler."""
from itertools import permutations
from pathlib import Path
from unittest import TestCase

from training.reuse import concurrency as c
from training.reuse.admission import schedule
from training.reuse.paired import export


class ProjectionTest(TestCase):
    def test_brute_force_with_unequal_requests_and_idle_slots(self):
        lengths = [3, 4, 1, 2, 3]
        orders = list(permutations(range(len(lengths))))
        for slots in (1, 2, 4):
            result = c.project(lengths, orders, slots)
            for order, calls in zip(orders, result, strict=True):
                waiting = [lengths[i] for i in order]
                active = []
                ticks = 0
                while waiting or active:
                    while waiting and len(active) < slots:
                        active.append(waiting.pop(0))
                    active = [x-1 for x in active if x > 1]
                    ticks += 1
                self.assertEqual(calls, ticks)
                if slots == 2:
                    old = schedule([lengths[i] for i in order], True)
                    self.assertEqual(calls, max(t for _, _, t in old))

    def test_invalid_work(self):
        for sizes, order, slots in (([1], [[0]], 3), ([0], [[0]], 1), ([1, 2], [[0, 0]], 2),
                                    ([1], [[0]], True), ([3], [], 1), ([2, 1], [[0, 1], [1, 2]], 2)):
            with self.assertRaises(ValueError):
                c.project(sizes, order, slots)

    def test_published_projections(self):
        folder = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
        records = list(c.compare(folder))
        self.assertEqual(export(records), (folder/"verification-rows.csv").read_text())
        for t in records:
            self.assertEqual(t["slots"]*(t["candidates"]+1), 64)
            self.assertLessEqual(t["verifier_rows"], 64*t["calls"])
            if t["slots"] > 1:
                self.assertEqual(t["orders"], t["improved"]+t["ties"]+t["worse"])
