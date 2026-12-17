from pathlib import Path
import csv
import unittest

from training.reuse.length_choice import METHODS, group_times, summaries


class LengthChoice(unittest.TestCase):
    def setUp(self):
        # Each of the first two lengths wins one repeat. Eleven wins their sum.
        self.rows = [dict(prompt=1, job="14372201", repeat=j, method=m, output_tokens=12,
                          verifier_steps=4, seconds=t, serial_same="1")
                     for m, pair in zip(METHODS, [(1, 7), (4, 2), (6, 6), (1, 1)])
                     for j, t in enumerate(pair)]

    def test_one_choice_per_prompt_both_repeats(self):
        r, = group_times(self.rows[::-1], ["gsm8k"])
        self.assertEqual((r["tokens"], r["hindsight_sec"], r["spine_sec"]), (24, 6, 2))

    def test_reject_changed_or_missing_measurements(self):
        for key, value in [("prompt", 3), ("repeat", 9), ("serial_same", "0"), ("job", "other"),
                           ("seconds", float("nan")), ("output_tokens", 10), ("verifier_steps", -1)]:
            with self.assertRaises(ValueError):
                group_times([dict(self.rows[0], **{key:value})]+self.rows[1:], ["gsm8k"])
        for batch in (self.rows[:-1], self.rows+self.rows[:1]):
            with self.assertRaises(ValueError):
                group_times(batch, ["gsm8k"])

    def test_panel_totals(self):
        root = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
        if not root.is_dir():
            self.skipTest("The training-only Slurm bundle excludes published measurements")
        with (root/"a6000-14372201.csv").open() as stream:
            math, other, total = summaries(group_times(csv.DictReader(stream)))
        self.assertEqual((total["tokens"], total["checks7"], total["checks11"]), (2146, 454, 416))
        self.assertAlmostEqual(total["tokens"]/total["hindsight_sec"], 146.9218, places=4)
        self.assertAlmostEqual(math["saved_sec"]/total["saved_sec"], .88271721)
        self.assertAlmostEqual(other["saved_sec"], total["saved_sec"]-math["saved_sec"])
