"""Check the public vote records and keep repeated observations paired."""
from pathlib import Path
from unittest import TestCase

from training.reuse.literal_summary import compare, load, unpack
from training.reuse.paired import export

ROOT = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
SOURCE = ROOT/"compact-votes-14393674.csv"


class LiteralSummaryTest(TestCase):
    def test_reference(self):
        rows = load(SOURCE)
        summary = compare(rows)
        self.assertEqual(len(summary), 18)
        self.assertEqual(export(summary), (ROOT/"compact-votes-14393674-changes.csv").read_text())
        s, = [r for r in summary if (r["method"], r["reference"], r["metric"])
              == ("learned-next", "uniform-next", "chain")]
        self.assertEqual((s["total"], s["control"], s["improved"], s["worse"]), (183, 194, 1, 9))

    def test_bad_record(self):
        rows = load(SOURCE)
        for field, value in [("length", "6"), ("unique_best", "2"), ("mass", "nan"),
                             ("tree15", "7"), ("method", "original"), ("window", "2")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                unpack([rows[0], {**rows[1], field: value}, *rows[2:]])
        with self.assertRaises(ValueError):
            unpack(rows[:-1])
        with self.assertRaises(ValueError):
            unpack([dict(rows[0], chain="0"), *rows[1:]])
        with self.assertRaises(ValueError):
            load(ROOT/"compact-votes-14393674-changes.csv")
