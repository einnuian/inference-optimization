"""Check the public rows against the completed CPU interventions."""
import csv
from pathlib import Path
import unittest

from training.reuse.quality_export import margin, summarize


def rows(name):
    folder = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
    if not folder.exists():
        raise unittest.SkipTest("Measurement records stay outside cluster code releases")
    with (folder/("qwen-cpu-"+name+".csv")).open() as f:
        return list(csv.DictReader(f))


class QualityEvidence(unittest.TestCase):
    def test_controls_and_positions(self):
        probes = rows("positions-14455359")
        a, b, c = summarize(probes)
        self.assertEqual([x["total"] for x in (a, b, c)], [28, 28, 5])
        self.assertEqual([x["changed"] for x in (a, b, c)], [6, 0, 0])
        self.assertEqual([a["ties"], a["tied_changes"], a["natural"], a["changed_natural"]], [20, 6, 19, 2])
        self.assertLess(a["maximum"], min(b["minimum"], c["minimum"]))
        with self.assertRaises(ValueError):
            list(summarize(probes[:-1]))

    def test_forced_and_fresh(self):
        conditions = rows("schedules-14455737")
        self.assertEqual(len(conditions), 12)
        for x in conditions:
            flip = x["position"] == "14" and x["source"] == "sglang-target" and x["schedule"] != "incremental"
            self.assertEqual(int(x["changed_grade"]), flip)
            if flip:
                self.assertEqual(x["first_change_from_incremental"], "47")
        raw = rows("readout-14455870")
        self.assertEqual(len(raw), 7)
        self.assertEqual(len({float(x["fp32_head_margin"]) for x in raw
                              if x["history"] == "one" and x["prompt_width"] == "89"}), 1)
        self.assertTrue(all(int(x["incremental_choice"]) == int(x["history"] == "one") for x in raw))

    def test_forcing_the_two_different_positions(self):
        values = rows("choices-14455926")
        self.assertEqual(len(values), 8)
        for row in values:
            early = row["position"] == "47"
            incremental = row["schedule"] == "incremental"
            expected = incremental if early else row["forced"] == "has"
            self.assertEqual(row["status"] == "correct", expected)
            self.assertEqual(row["next_difference"], {"Jeremy": "64", "he": "71"}.get(row["forced"], ""))
            self.assertEqual(float(row["gap"]), .125 if early else (0 if incremental else .25))

    def test_margin_follows_the_two_identified_tokens(self):
        x = dict(chosen=4, ids=[4, 8, 5], gap=.25)
        self.assertEqual(margin(x, 4, 8), .25)
        self.assertEqual(margin(x, 8, 4), -.25)
        with self.assertRaises(ValueError):
            margin(x, 4, 5)
