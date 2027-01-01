"""Protect split membership and distinguish prompt repetition from source identity."""
import unittest

from training.reuse.h100_families import summarize


def item(index, group, history, *, split="train", reason="included"):
    return dict(id=f"part:{index}", group_id=group, input_sequence_sha256=history,
                prompt_sha256=group + "p", conversation_sha256=str(index),
                source="toy", split=split, reason=reason)


class DiversityTest(unittest.TestCase):
    def setUp(self):
        self.records = [item(0, "a", "x"), item(1, "a", "y"),
                        item(2, "a", "y", split=None, reason="duplicate-input-sequence"),
                        item(3, "b", "z", split="test")]
        self.selected = {i: "a" for i in range(3)}

    def counts(self):
        return summarize(iter(self.records), {"part": 0}, self.selected, {"b"}, 4)

    def test_units(self):
        res = self.counts()
        self.assertEqual([res[k] for k in ("rows", "families", "normalized_histories",
                                           "first_prompt_strings", "extras")], [3, 1, 2, 1, 1])
        self.assertEqual(res["original_conversations"], 3)
        self.assertEqual(res["disposition"]["duplicate-input-sequence"], 1)

    def test_hidden_overlap(self):
        self.records[3]["input_sequence_sha256"] = "x"
        with self.assertRaisesRegex(ValueError, "protected"):
            self.counts()

    def test_invalid_ids(self):
        self.selected[3] = "b"
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            self.counts()
        self.records[1]["id"] = "part:0"
        with self.assertRaisesRegex(ValueError, "order"):
            self.counts()
