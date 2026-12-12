import unittest
from types import SimpleNamespace as NS

from training.reuse.math_panel import FROZEN, encode, grade, normalize, scan, score, selected


class TestCompleteMath(unittest.TestCase):
    def test_last_box_and_missing_stops(self):
        self.assertEqual(score(r"\boxed{14} and \boxed {1,000.00}", "1000", True), "correct")
        self.assertEqual(score(r"\boxed{14}\boxed{10,00}", "14", True), "invalid_box")
        self.assertEqual(score(r"\boxed{14}\boxed{}", "14", True), "invalid_box")
        self.assertEqual(score(r"\boxed{14}\boxed{15}", "14", True), "wrong")
        self.assertEqual(score(r"\boxed{14}", "14", False), "capped")
        self.assertEqual(score(r"The answer is 14.", "14", True), "no_box")
        self.assertEqual(score(r"\boxed{14 dollars}", "14", True), "invalid_box")
        self.assertEqual(score(r"\boxed{14}\boxed{15", "14", True), "invalid_box")
        with self.assertRaises(ValueError):
            score("10", "unknown", True)

    def test_every_case_counts(self):
        tok = NS(decode=lambda ids, **kw: r"\boxed{42}")
        self.assertEqual(grade(tok, [6, 5], {5}, "42", 2), "correct")
        self.assertEqual(grade(tok, [6, 1], {5}, "42", 2), "capped")
        for ids in ([], [6], [5, 6], [1, 2, 5]):
            with self.assertRaises(ValueError):
                grade(tok, ids, {5}, "42", 2)

    def test_stratification_and_held_labels(self):
        sample = [{"question": "q"*(i+1), "answer": "#### 13"} for i in range(80)]
        seq = selected(sample)
        self.assertEqual([k//20 for k in seq], [0, 1, 2, 3]*8)
        self.assertEqual(len(set(FROZEN)), 32)
        self.assertEqual(len(set(seq)), 32)
        def encode_one(chat, **kw):
            self.assertFalse(kw["enable_thinking"])
            self.assertNotIn("13", chat[0]["content"])
            return [len(chat[0]["content"])]
        items = encode(NS(apply_chat_template=encode_one), sample)
        self.assertTrue(all(x.gold == "13" for x in items))

    def test_overlap_in_an_answer(self):
        tokenizer = NS(batch_decode=lambda batch, **kw: batch)
        rows = [dict(prompt_ids="unrelated", completion_ids="Extract\nSTring.  Ｂ. here")]
        result = scan(tokenizer, rows, [normalize("String. B.")])
        self.assertEqual(result, {"prompt_ids": 0, "completion_ids": 1})
