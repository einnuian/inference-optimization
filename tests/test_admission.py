"""Compare online scheduling and both bounds against exhaustive small examples."""
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.reuse.admission import SOURCES, compare, packed_bound, project, schedule


class AdmissionTests(TestCase):
    def test_original_order_and_slot_reuse(self):
        work = [9, 14, 14, 17, 18, 11, 15, 23]
        paired = schedule(work, False)
        self.assertEqual([x[1] for x in paired], [0, 0, 14, 14, 31, 31, 49, 49])
        online = schedule(work, True)
        self.assertEqual(online[:4], [(0, 0, 9), (1, 0, 14), (0, 9, 23), (1, 14, 31)])
        self.assertEqual(max(e for _, _, e in online), 65)
        for bad in ([], [1, -1], [0], [False], [3.5]):
            with self.assertRaises(ValueError):
                schedule(bad, True)

    def test_packing_and_fixed_pair_limits(self):
        for work in ([2, 5], [5, 5, 5, 1], [3, 5, 2, 8, 1, 3], [8, 5, 2, 1, 9, 6]):
            def cost(order):
                return sum(max(a, b) for a, b in zip(order[::2], order[1::2]))
            self.assertEqual(min(map(cost, permutations(work))), cost(sorted(work)))
            all_splits = []
            for slots in product((0, 1), repeat=len(work)):
                left = sum(x for x, slot in zip(work, slots) if slot == 0)
                all_splits.append(max(left, sum(work)-left))
            self.assertEqual(packed_bound(work), min(all_splits))
            for order in set(permutations(work)):
                rounds = max(e for _, _, e in schedule(order, True))
                self.assertTrue(min(all_splits) <= rounds <= cost(order))

    def test_asymmetric_assignment_counts_both_requests(self):
        rows = [{"case": i+1, "tokens": 20, "d23-w31": x, "d23-w15": x+1, "d23-w47": x-1}
                for i, x in enumerate([5, 9]*4)]
        metrics = project("arithmetic", 23, rows)
        self.assertEqual(metrics["best_fixed_split"], 32)
        self.assertEqual(metrics["fixed_pairs"], 36)
        self.assertEqual(metrics["best_fixed_pairs"], 28)
        self.assertEqual(metrics["best_packing"], 28)
        self.assertEqual(2*metrics["dual_calls"]+metrics["solo_calls"], metrics["checks"])
        for changed in [rows[::-1], rows[1:], [*rows[:-1], dict(rows[-1], tokens=3)]]:
            with self.assertRaises(ValueError):
                project("arithmetic", 23, changed)

    def test_inputs_are_pinned(self):
        with TemporaryDirectory() as folder:
            for name, _, _ in SOURCES.values():
                (Path(folder)/name).write_text("truncated")
            with self.assertRaises(ValueError):
                list(compare(Path(folder)))
