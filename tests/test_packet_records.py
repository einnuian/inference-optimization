"""Test end-to-end timing reconstruction without any access to private prompts."""
from copy import deepcopy
import unittest

from test_packet_decode import system, drafter
from training.reuse.packet_decode import generate
from training.reuse.packet_records import paths, record, sequence, summarize, verify
from training.reuse.packet_study import MAX_HITS, METHODS, SERIAL, warmup


def example():
    labels = list("abcd")
    data = dict(labels=labels, inputs=[[i] for i in range(4)], methods=["serial", "chain"],
                layouts={"serial": [1, False], "chain": [8, False]}, cap=3, eos=[3])
    result = []
    audit = []
    for name in data["methods"]:
        for i in range(4):
            events = ([[0, 0, 1, 0, [], [t], []] for t in [2, 3]] if name == "serial" else
                      [[7, 2, 2, 0, list(range(2, 9)), list(range(2, 10)), list(range(7))]])
            audit.append(dict(method=name, index=i, ids=[1, 2, 3], events=events))
    for key in sequence(labels, data["methods"]):
        rep, order, group, method = key
        n = len(group)
        events = audit[0 if method == "serial" else 4]["events"]
        row = dict(first=[0.05]*n, ready=[0.8]*n, seconds=1., ids=[[1, 2, 3] for _ in group],
                   steps=[[e[:4] for e in events] for _ in group], calls=len(events))
        result.append(record(data, key, row))
    return data, result, audit


def check(data, rows):
    return verify(data, rows, "serial", dict(serial=0, chain=7))


class Accounting(unittest.TestCase):
    def test_protocol(self):
        data, rows, audit = example()
        truth, traces = check(data, rows)
        paths(data, audit, truth, traces)
        totals = summarize(data, rows, truth, ["wrong", "wrong", "correct", "correct"])
        self.assertEqual([r["gpu_s_per_correct"] for r in totals], [2, 2, .5, .5])
        self.assertEqual([r["calls"] for r in totals], [16, 8, 4, 2])
        self.assertEqual([r["tokens_s"] for r in totals], [3, 3, 12, 12])
        self.assertEqual([r["tokens"] for r in totals], [24]*4)
        for row in summarize(data, rows, truth, ["wrong"]*4):
            self.assertIsNone(row["gpu_s_per_correct"])
        arms = [(r["indices"], r["method"]) for r in rows]
        self.assertEqual(arms[:10], arms[10:][::-1])
        self.assertEqual(len(list(sequence(range(8), METHODS))), 140)
        self.assertEqual(MAX_HITS[SERIAL], 0)
        self.assertEqual(max(MAX_HITS.values()), 31)

    def test_reject_drift(self):
        data, rows, audit = example()
        with self.assertRaises(ValueError):
            check(data, rows[1:])
        j = next(i for i, r in enumerate(rows) if len(r["indices"]) == 4 and r["method"] == "chain")
        for change in (dict(seconds=float("inf")), dict(ready=[0.02]*4), dict(calls=4),
                       dict(ids=[[1, 4, 3]]*4), dict(steps=[[[7, 3, 2, 0]]]*4), dict(first=[.1,.2,.1,.3]),
                       dict(steps=[[[7, 1, 2, 0]]]*4), dict(prompts="stale")):
            altered = deepcopy(rows)
            altered[j].update(change)
            with self.assertRaises((ValueError, ArithmeticError)):
                check(data, altered)
        truth, traces = check(data, rows)
        for bad in (audit[:-1], audit[::-1]):
            with self.assertRaises(ValueError):
                paths(data, bad, truth, traces)
        audit[-1]["events"][0][6][-1] = 0
        with self.assertRaises(ValueError):
            paths(data, audit, truth, traces)

    def test_all_warmup_methods_with_independent_owners(self):
        engine, prompts = system()
        prompts = [p[:, -1:] for p in prompts]
        drafts = {name: [drafter(layout) for _ in prompts] for name, layout in METHODS.items()}
        self.assertEqual(set(warmup(engine, drafts, prompts, {32})), set(METHODS))
        batch, _ = generate(engine, prompts, drafts[SERIAL], METHODS[SERIAL], 64, {32})
        self.assertEqual([len(ids) for ids, _ in batch], [3, 1, 26, 12])
