"""Exercise the test split without loading a model or an answer key."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from training.reuse.heldout import (BANDS, CAP, CODE, QUOTAS, SUFFIX, Request, choose,
                                    identity, inventory, verified)
from training.reuse.math_panel import Overlap


def pool():
    out = {}
    for name, (labels, quota) in QUOTAS.items():
        for group in labels:
            for i in range(quota+3):
                key = f"{name}/{group}/{i}"
                out[key] = Request(key, name, group, i >= quota, key)
    return out


class Heldout(unittest.TestCase):
    def test_stratified_order(self):
        data = pool()
        ordered = choose(data, {})
        self.assertEqual(ordered, choose(dict(reversed(tuple(data.items()))), set()))
        for name, (groups, n) in QUOTAS.items():
            expected = list(groups)*n
            self.assertEqual([data[k].group for k in ordered[name]], expected)
            self.assertFalse(any(data[k].reserve for k in ordered[name]))

    def test_refill_one(self):
        data = pool()
        original = choose(data, set())
        removed = original["mt-bench"][1]
        changed = choose(data, {removed})
        added, = set(changed["mt-bench"])-set(original["mt-bench"])
        self.assertEqual(data[added].group, data[removed].group)
        self.assertTrue(data[added].reserve)
        self.assertNotIn(removed, changed["mt-bench"])
        self.assertEqual(original["humaneval"], changed["humaneval"])

    def test_explicit_shortfall(self):
        data = pool()
        for task in ("gsm8k", "humaneval"):
            blocked = {k for k, r in data.items() if r.task == task and r.group == BANDS[0]}
            # The remaining bands can fill the total, yet would change the estimand.
            for i in range(40):
                data[str(i)] = Request(str(i), task, BANDS[1], True, str(i))
            with self.assertRaisesRegex(ValueError, "Length band shortfall"):
                choose(data, blocked)
        with self.assertRaises(ValueError):
            choose(data, {"missing"})
        with self.assertRaisesRegex(ValueError, "Insufficient screened inputs"):
            choose(data, {k for k, r in data.items() if r.task == "mt-bench"})

    def test_category_reassignment(self):
        data = pool()
        blocked = [k for k, r in data.items() if r.group == "math"][:5]
        out = choose(data, set(blocked))["mt-bench"]
        counts = Counter(data[x].group for x in out)
        self.assertEqual(sorted(counts.values()), [4, 6, 6, 6, 6, 6, 7, 7])
        self.assertEqual(len(set(out)), 48)

    def test_only_substantive_text_matches(self):
        q = "An independent question about birds"
        cases = [Request("a", "gsm8k", BANDS[1], False, q+SUFFIX),
                 Request("b", "humaneval", BANDS[0], False, CODE+"def f(value):\n")]
        overlap = Overlap({r.id: {"question": r.bare()} for r in cases})
        self.assertEqual(overlap.match(SUFFIX+CODE), set())
        self.assertEqual(overlap.match(CODE+"def F(value):\n"), {"b"})
        self.assertEqual(overlap.match(q.upper()), {"a"})
        with self.assertRaises(ValueError):
            Request("c", "humaneval", "band", False, q).bare()

    def test_exclusion_and_duplicate_checks(self):
        data = pool()
        with patch("training.reuse.heldout.tokenize", side_effect=lambda tok, s: list(s.encode())):
            d = identity(data, {"train": []}, None)
            self.assertEqual(len(d["items"]), 192)
            self.assertEqual(d["cap"], CAP)
            self.assertTrue(all("message" not in x and "answer" not in x for x in d["items"]))
        for wrong in ([], [1], [0]*8192):
            with patch("training.reuse.heldout.tokenize", return_value=wrong), self.assertRaises(ValueError):
                identity(data, {}, None)

    def test_input_or_receipt_mismatch(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"gsm8k-primary.jsonl").write_text("altered")
            with self.assertRaises(ValueError):
                inventory(folder)
            (folder/"panel.json").write_text("{}")
            with self.assertRaises(ValueError):
                verified(None, None, folder, "bad")
