from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.reuse import golem_panel as p
from training.reuse.heldout import Request
from training.reuse.math_panel import SUFFIX


def questions(n=30):
    return {f"item{i}": Request(f"item{i}", "gsm8k", p.BANDS[i % 4], False,
             f"Question {i}." + SUFFIX) for i in range(n*4)}


class TestGolemPanel(unittest.TestCase):
    def test_pick(self):
        rows = questions()
        keep, rejected = {"item1", "item2"}, {"item7"}
        panel = p.select(rows, keep, rejected)
        self.assertFalse(set(panel) & (keep | rejected))
        self.assertEqual(len(set(panel)), p.COUNT)
        self.assertEqual([rows[k].group for k in panel], list(p.BANDS)*24)
        self.assertEqual(panel, p.select(dict(reversed(rows.items())), keep, rejected))

    def test_history(self):
        self.assertEqual(len(p.A100), 125)
        base = Path(__file__).resolve().parents[1]/"measurements/results"
        if base.exists():
            p.verify_history(base)
        with TemporaryDirectory() as tmp:
            first = Path(tmp)/next(iter(p.HISTORY))
            first.parent.mkdir()
            first.write_text("prompt_id\n")
            with self.assertRaisesRegex(ValueError, "Changed A100"):
                p.verify_history(Path(tmp))

    def test_overlap(self):
        base = "one two three four five six seven eight nine ten eleven twelve"
        rows = questions(24)
        def row(k, msg, reserve=False):
            rows[k] = Request(k, "gsm8k", p.BANDS[0], reserve, msg+SUFFIX)
        row("gsm8k/test/24", base)
        row("a", base.upper()+" other")
        row("z", "separate")
        row("b", "a separate input")
        row("extra", "reserve", True)
        self.assertEqual(set(p.select(rows, set(), {"z"})), set(questions(24)))

    def test_peer_duplicate(self):
        rows = questions(24)
        base = "one two three four five six seven eight nine ten eleven twelve"
        for i in (0, 1):
            rows[f"item{i}"] = Request(f"item{i}", "gsm8k", p.BANDS[i], False, base+f" {i}"+SUFFIX)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            p.select(rows, set(), set())

    def test_shortfall_and_unknown(self):
        with self.assertRaises(ValueError):
            p.select(questions(23), set(), set())
        with self.assertRaises(ValueError):
            p.select(questions(), {"unknown"}, set())

    @patch.object(p, "inventory", return_value=questions())
    @patch.object(p, "protected", return_value=(set(), set()))
    def test_token_limits(self, *_):
        for inputs in ([[9]]*96, [[i] for i in range(95)]+[[9]*225]):
            with patch.object(p, "tokenize", side_effect=inputs), self.assertRaises(ValueError):
                p.build(Path("."), None, None)
        with patch.object(p, "tokenize", side_effect=[[i] for i in range(96)]):
            self.assertEqual(p.build(Path("."), None, None)["count"], 96)
