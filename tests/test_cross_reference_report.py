"""Check both decompositions of a paired difference and the reference-only control."""
from unittest import TestCase

from test_branch_summary import sample
from training.reuse.cross_reference_report import compare
from training.reuse.cross_references import combine


class TestCrossReport(TestCase):
    @staticmethod
    def rows():
        data = sample()
        off = [dict(r, length=7 if r["length"] == 6 else 6) for r in data if not r["same_reference"]]
        return combine(data, off, 4)

    def test_perfect_label_stability(self):
        result = compare(self.rows(), 4, 110)
        self.assertEqual(len(result["levels"]), 32)
        self.assertTrue(all(r["total"] == 0 for r in result["changes"]))
        a = [r for r in result["levels"] if r["metric"] == "first8"]
        self.assertEqual([(r["read_sum"], r["dense_sum"]) for r in a], [(9, 3)]*4)
        self.assertEqual(len({r["low"] for r in a}), 1)

    def test_bidirectional_differences_and_interaction(self):
        rows = self.rows()
        for r in rows:
            if r["window"] == 3 and r["model"] == "compact-read":
                r["first_rank"] = 8 if r["protocol"] == r["reference"] == "streamed" else 0
        report = compare(rows, 4, 11)
        changes = {(r["change"], r["held_at"]): r for r in report["changes"]
                   if r["model"] == "compact-read" and r["metric"] == "first8"}
        for axis in ("history", "reference"):
            self.assertEqual(changes[axis, "recorded_causal"]["total"], 0)
            self.assertEqual(changes[axis, "streamed"]["improved"], 3)
        self.assertEqual(changes["interaction", "both"]["total"], 3)
        self.assertEqual(changes["joint", "neither"]["windows_changed"], 1)

    def test_duplicate_or_missing_trial(self):
        rows = self.rows()
        for bad in (rows[1:], [rows[-1]]+rows[1:]):
            with self.assertRaises(ValueError):
                compare(bad, 4, 11)
