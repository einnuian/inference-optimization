"""Verify four-slot grades and reconstruct work from private answer records."""
from copy import deepcopy
from unittest import TestCase

from test_slot_decode import run
from training.reuse import slot_cpu as cpu


def rows():
    traces = []
    for p in cpu.POLICIES:
        ids, d, _, order = run(p)
        traces.append(dict(policy=p, ids=ids, details=d, completion_order=order))
    return [dict(policy="transformers", ids=deepcopy(traces[0]["ids"]))]+traces


def score(data):
    return cpu.summarize(data, lambda i, ids: "correct" if i < 6 else "wrong", cap=35, eos={32})


class TestCPU(TestCase):
    def test_every_grade_and_row(self):
        totals, answers = score(rows())
        self.assertEqual((len(totals), len(answers)), (9, 72))
        for j, t in enumerate(totals):
            self.assertEqual(t["correct"], 6)
            self.assertEqual(t["same_ordinary"], 8)
            entries = answers[8*j:8*(j+1)]
            if not j:
                self.assertEqual(t["calls"], "")
                continue
            self.assertEqual(t["calls"], max(r["finish"] for r in entries))
            self.assertEqual(t["checks"], sum(r["checks"] for r in entries))
            self.assertEqual(t["rows"], sum(r["rows"] for r in entries))
            self.assertEqual(t["calls"], sum(t[f"active_{i}"] for i in range(1, 5)))
        self.assertEqual(totals[-1]["rows"], totals[-1]["calls"]*64)
        self.assertEqual(totals[1]["drafts"], 0)

    def test_different_output_and_equal_work(self):
        data = rows()
        data[-1]["ids"][1][2] += 1
        totals, answers = score(data)
        self.assertEqual(totals[-1]["same_ordinary"], 7)
        self.assertEqual(answers[-7]["first_difference"], 3)

    def test_missing_or_inconsistent_evidence(self):
        data = rows()
        for key in ("order", "start", "bad_ordinary", "missing", "condition", "rows"):
            r = deepcopy(data)
            if key == "order":
                r[1]["completion_order"].reverse()
            elif key == "start":
                r[1]["details"]["starts"][0][1] = 1
            elif key == "bad_ordinary":
                r[0]["ids"][0][0] = -1
            elif key == "missing":
                r.pop()
            elif key == "rows":
                r[-1]["details"]["summary"]["rows"] -= 1
            else:
                r[1], r[2] = r[2], r[1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(r)
