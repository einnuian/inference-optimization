"""Check that reply counts reconcile across nonidentical source splits."""
import unittest

from training.reuse.shared_accounting import summarize


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id="first:0", reason="duplicate-input-sequence", split=None),
            dict(id="first:1", reason="included", split="train"),
            dict(id="last:0", reason="evaluation:ref", split=None),
            dict(id="last:1", reason="included", split="test"),
            dict(id="last:2", reason="included", split="train")]
        self.offsets = {"first": 0, "last": 2}
        self.counts = {"included": 3, "duplicate-input-sequence": 1, "evaluation": 1}
        self.member = ([1, 1, 1, 1, 0], [3, 4, 2, 5, 7], [1, 1, 0, 1, 1])

    def test_disjoint_counts(self):
        result = summarize(self.rows, self.offsets, self.member, self.counts)
        self.assertEqual(result["available"], {"duplicate-input-sequence": 3, "train": 4, "test": 5})
        self.assertEqual(result["unavailable"], {"evaluation": 2})

    def test_changed_source(self):
        with self.assertRaisesRegex(ValueError, "order"):
            summarize(self.rows[::-1], self.offsets, self.member, self.counts)
        with self.assertRaisesRegex(ValueError, "coverage"):
            summarize(self.rows[:-1], self.offsets, self.member, self.counts)
