"""Check the registered scoring rules without using held-out solutions."""
import unittest

from training.reuse.heldout import CODE, Request
from training.reuse.heldout_keys import mark


class AnswerKeys(unittest.TestCase):
    def test_math_and_early_stops(self):
        task = Request("k", "gsm8k", "b", False, "question")
        keys = {"k": {"answer": "1200"}}
        self.assertEqual(mark(task, r"\boxed{1,200}", True, keys), "correct")
        self.assertEqual(mark(task, r"\boxed{1200} or \boxed{4}", True, keys), "wrong")
        self.assertEqual(mark(task, r"\boxed{1200}", False, keys), "capped")
        self.assertEqual(mark(task, "1200", True, keys), "no_box")
        with self.assertRaises(ValueError):
            mark(task, "1200", None, keys)

    def test_full_completion_is_verbatim(self):
        p = "def f(x):\n"
        task = Request("k", "humaneval", "b", False, CODE+p)
        keys = {"k": {"test": "def check(f): assert f(3)==6", "entryPoint": "f"}}
        seen = []
        def run(src, checks, name):
            seen.append(src)
            return "pass" if src == p+"    return 2*x\n" else "syntax"
        good = "    return 2*x\n"
        fenced = chr(96)*3+"python\n"+good+chr(96)*3
        self.assertEqual(mark(task, good, True, keys, run), "correct")
        self.assertEqual(mark(task, fenced, True, keys, run), "code_syntax")
        self.assertEqual(mark(task, good, False, keys, run), "capped")
        self.assertEqual(seen, [p+good, p+fenced])
        with self.assertRaises(ValueError):
            mark(task, good, True, keys)

    def test_chat_needs_a_judgment(self):
        task = Request("c", "mt-bench", "math", False, "reason")
        self.assertEqual(mark(task, "an answer", True, {}), "unjudged")
        self.assertEqual(mark(task, "unfinished", False, {}), "capped")
