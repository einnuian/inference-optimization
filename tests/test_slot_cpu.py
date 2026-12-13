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
    def test_private_and_grouped_methods(self):
        data = rows()[:4]
        for name in ("individual", "shared"):
            data.append(dict(deepcopy(data[3]), policy=name))
        totals, answers = cpu.summarize(data, lambda i, ids: "correct", cap=35, eos={32}, grouped=True)
        self.assertEqual([r["policy"] for r in totals[1:]], list(cpu.NAMES))
        self.assertEqual(len(answers), 48)
        self.assertEqual(totals[-2]["checks"], totals[-1]["checks"])
        data[-1]["details"]["summary"]["rows"] -= 1
        with self.assertRaises(ValueError):
            cpu.summarize(data, lambda i, ids: "correct", cap=35, eos={32}, grouped=True)

    def test_projected_histories(self):
        trace = dict(details=dict(summary=dict(calls=2), starts=[[0, 0], [1, 0], [0, 1]],
                                  steps=[[[15, 0, 1, 0]], [[15, 3, 4, 0], [15, 1, 2, 0]], [[15, 1, 2, 0]]]))
        locations = [(1, 0, 29), (1, 1, 51), (2, 0, 35), (2, 1, 55)]
        values = [dict(call=i, owner=j, active=2, prefix=k, different=0, max_error=0., mean_error=0.,
                       scores=15*151936, same_top16_rows=15, same_first_choice=15, same_ids=1,
                       same_structure=1, same_tree=1) for i, j, k in locations]
        cpu.validate_projections(values, trace, [29, 51, 35])
        changed = dict(different=1, max_error=1., mean_error=1/(15*151936), same_first_choice=14,
                       same_top16_rows=14, same_tree=0, same_ids=0)
        cpu.validate_projections([dict(values[0], **changed)]+values[1:], trace, [29, 51, 35])
        for bad in (dict(prefix=56), dict(owner=0), dict(active=3), dict(different=1),
                    dict(same_tree=0), dict(max_error=float("nan")), dict(scores=2), dict(same_first_choice=14)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cpu.validate_projections(values[:-1]+[dict(values[-1], **bad)], trace, [29, 51, 35])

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
