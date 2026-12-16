"""Keep comparisons matched by horizon and prompt, with zero requests intact."""
import unittest

from test_route_study import specimen
from training.reuse.depth_pairs import analyze, paired_rows, properties


class PairedDepth(unittest.TestCase):
    def test_grouped_changes(self):
        data = [specimen(i, n=20+i, d=31) for i in range(5)]
        rows, limits = analyze("spine", 128, data)
        self.assertFalse(limits)
        self.assertEqual(len(rows), 21*len(data))
        values = paired_rows(rows, extension=False)
        self.assertEqual(len(values), 21)
        for r in values:
            self.assertEqual(r["start"]-r["end"], r["gained"]-r["lost"])
            self.assertEqual(r["wins"]+r["ties"]+r["losses"], len(data))
            self.assertAlmostEqual(r["break_even_ratio"], r["start"]/r["end"])
        for bad in (rows[1:], rows+rows[:1], rows[:-1]+[dict(rows[-1], stratum="new")]):
            with self.assertRaises(ValueError):
                paired_rows(bad, extension=False)

    def test_terminal_and_full_tail(self):
        data = [specimen(i) for i in range(7)] + [specimen(7, n=0)]
        rows, limits = analyze("compact", 128, data)
        self.assertFalse(rows)
        self.assertEqual(properties([]), dict(calls=0, extendible=0, full_tail=0, ideal=0))
        values = paired_rows(limits, extension=True)
        self.assertEqual(len(values), 4)
        for r in values:
            self.assertEqual(r["prompts"], 8)
            if r["after"] == "ideal":
                self.assertGreaterEqual(r["saved_pct"], 0.)
                self.assertEqual(r["losses"], 0)
        with self.assertRaises(ValueError):
            paired_rows(limits+limits[-1:], extension=True)
