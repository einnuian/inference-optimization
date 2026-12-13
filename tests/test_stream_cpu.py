"""Check the answer and queue tables against independent request histories."""
from copy import deepcopy
from unittest import TestCase

from test_stream_decode import run
from training.reuse import stream_cpu as cpu
from training.reuse.stream_probe import evidence


def inputs():
    rows = []
    starts = [15, 31, 2, 19, 6, 27, 20, 4]
    for p, refill in cpu.KEYS:
        if refill is None:
            rows.append(dict(policy=p, ids=[list(range(s+1, 33)) for s in starts]))
        else:
            results, slots, stats, order = run(p, starts, refill)
            info = evidence(results, slots, stats["calls"], 35, {32}, p, refill)
            rows.append(dict(policy=p, refill=refill, ids=[s for s, _ in results],
                             details=info, completion_order=order))
    return rows


def score(rows):
    return cpu.summarize(rows, lambda i, ids: "correct" if i < 7 else "wrong", cap=35, eos={32})


class CPUStudyTest(TestCase):
    def test_recheck_every_answer_and_decision(self):
        totals, answers = score(inputs())
        self.assertEqual((len(totals), len(answers)), (15, 120))
        for j, r in enumerate(totals):
            self.assertEqual(r["correct"], 7)
            self.assertEqual(r["same_ordinary"], 8)
            if r["schedule"] == "ordinary":
                self.assertEqual(r["calls"], "")
                continue
            items = answers[8*j:8*(j+1)]
            self.assertEqual(r["calls"], max(t["finish"] for t in items))
            self.assertEqual(r["checks"], sum(t["checks"] for t in items))
            self.assertEqual(r["checks"], 2*r["shared"]+r["solo"])
            self.assertEqual(r["wide_calls"], r["solo"] if r["policy"] == "expand" else 0)

    def test_different_tokens_and_equal_steps(self):
        rows = inputs()
        rows[2]["ids"][0][3] += 1
        totals, answers = score(rows)
        self.assertEqual(answers[16]["first_difference"], 4)
        self.assertEqual(totals[2]["same_ordinary"], 7)
        self.assertEqual(totals[2]["same_pairs"], 7)
        self.assertEqual(totals[2]["same_decisions"], 8)
        self.assertEqual(cpu.first_difference([1, 2], [1, 2, 3]), 3)

    def test_missing_or_inconsistent_evidence(self):
        rows = inputs()
        for key in ("order", "start", "bad_ordinary", "missing", "condition"):
            r = deepcopy(rows)
            if key == "order":
                r[1]["completion_order"].reverse()
            elif key == "start":
                r[1]["details"]["starts"][0][1] = 1
            elif key == "bad_ordinary":
                r[0]["ids"][0][0] = -1
            elif key == "condition":
                r[-1]["refill"] = False
            else:
                r.pop()
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(r)
