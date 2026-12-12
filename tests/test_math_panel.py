import unittest
from types import SimpleNamespace as NS

from training.reuse.math_panel import FROZEN, Overlap, encode, grade, replace_overlaps, scan, score, selected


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
        result, blocked = scan(tokenizer, rows, Overlap({16: {"question": "String. B."}}))
        self.assertEqual(blocked, [16])
        self.assertEqual(result, {"prompt_ids": 0, "completion_ids": 1})

    def test_span_and_fallback_in_same_stratum(self):
        a = "the amount of lemonade in every second cup is greater than four"
        matcher = Overlap({7: {"question": "Compute how much money if " + a + " dollars."}})
        self.assertEqual(matcher.match("Two parts. " + a.replace(" ", " ... ") + "!"), {7})
        seq = replace_overlaps(tuple(range(64)), {2, 3, 6, 35})
        self.assertEqual((seq[2], seq[3], seq[6]), (34, 39, 38))
        self.assertTrue(all(i % 4 == k % 4 for i, k in enumerate(seq)))
        with self.assertRaises(ValueError):
            replace_overlaps(tuple(range(64)), set(range(0, 64, 4)))

    def test_deep_reserve_and_long_embedded_matches(self):
        chosen = replace_overlaps(tuple(range(256)), set(range(94)))
        self.assertEqual(chosen[0:4], (96, 97, 94, 95))
        self.assertEqual(len(set(chosen)), 32)
        long = " ".join(map(str, range(14)))
        table = Overlap({10: {"question": long}})
        self.assertEqual(table.match("aa"+long+"bb"), {10})
        self.assertEqual(table.match("none"), set())
        with self.assertRaises(ValueError):
            replace_overlaps(tuple(range(35)), set())
