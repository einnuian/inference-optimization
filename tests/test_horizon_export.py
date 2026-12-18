"""Check the paired development records and rejection of changed controls."""
import csv
from pathlib import Path
import unittest

from training.reuse.horizon_export import summary


class ExpansionRecords(unittest.TestCase):
    def test_probe(self):
        p = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse/compact-horizon-14455830.csv"
        with p.open() as f:
            rows = list(csv.DictReader(f))
        observed = list(summary(rows))
        self.assertEqual([r["full"] for r in observed], [125]*4)
        self.assertEqual([r["hits"] for r in observed], [189, 199, 178, 150])
        self.assertEqual([r["seven"] for r in observed], [2, 1, 2, 2])
        for k, n in (("tokens", 142), ("windows", 48), ("advances", 4)):
            self.assertEqual(sum(r[k] for r in observed), n)
        for bad in (rows[1:], rows+rows[:1], [dict(rows[0], perturbed_token_changes=1)]+rows[1:]):
            with self.assertRaises(ValueError):
                list(summary(bad))
