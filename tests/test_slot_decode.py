"""Compare shared verification with independent chains and recorded allocations."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_paired_decode import Bank, Engine, Script
from training.reuse.paired_decode import WIDE, cut
from training.reuse.slot_decode import POLICIES, SHORT, allocation, evidence, generate, verify


class ShortTree(Script):
    def propose(self, tokens, pos):
        r, reused = super().propose(tokens, pos)
        self.refiner.tree = cut(self.refiner.tree, 15)
        r.ids = r.ids[:, :15]
        return r, reused


def run(key, start=(30, 4, 23, 2, 13, 15, 21, 31), limit=35):
    engine = Engine()
    engine.banks.extend([Bank(), Bank()])
    policy = POLICIES[key]
    def draft():
        if policy.draft == SHORT:
            return ShortTree(31)
        if policy.draft is not None:
            return Script(63 if policy.draft == WIDE else 15)
    drafts = [draft() for _ in range(4)]
    prompts = [torch.tensor([[i, x]]) for i, x in enumerate(start)]
    order = []
    results, starts, calls = generate(engine, prompts, drafts, key, limit, {32},
                                     audit=True, finished=order.append)
    details = evidence(results, starts, calls, key, limit, {32})
    return [r[0] for r in results], details, engine.widths, order


class Tests(TestCase):
    def test_each_policy_follows_its_own_queue(self):
        for key in POLICIES:
            for start in ((30, 4, 23, 2, 13, 15, 21, 31), (31, 31, 8, 28, 4, 29), (4,), (31,)):
                ids, d, widths, order = run(key, start)
                self.assertEqual(ids, [list(range(x+1, 33)) for x in start])
                self.assertEqual(sorted(order), list(range(len(ids))))
                stats = verify(ids, d, key, 35, {32})
                self.assertEqual(stats["calls"], len(widths))
                self.assertEqual(stats["checks"], sum(map(len, widths)))
                self.assertEqual(stats["rows"], sum(y[1] for step in widths for y in step))
                for step in widths:
                    n = sum(t[1] for t in step)
                    self.assertLessEqual(n, 64)
                    if key == "four_expand":
                        self.assertEqual(n, 64)
        self.assertEqual(allocation(POLICIES["four_expand"], [9, 6, 8]), [15, 31, 15])

    def test_unused_rows_and_invalid_traces(self):
        for key in POLICIES:
            ids, d, widths, order = run(key, limit=1)
            self.assertFalse(widths)
            self.assertEqual(verify(ids, d, key, 1, {32})["calls"], 0)
        ids, d, _, _ = run("four_expand")
        for key in ("count", "owner", "extra", "path", "width", "order"):
            v = deepcopy(d)
            if key == "owner":
                v["starts"][4][0] = 3
            if key == "count":
                v["summary"]["rows"] += 1
            if key == "extra":
                v["steps"][0][0].append(2)
            if key == "path":
                v["steps"][0][0][1] = 15
            if key == "width":
                v["steps"][0][0][0] = 31
            if key == "order":
                v["starts"][1], v["starts"][3] = v["starts"][3], v["starts"][1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(ids, v, "four_expand", 35, {32})

    def test_after_one_finish_only_oldest_gets_31(self):
        ids, d, _, _ = run("four_expand", (30, 1, 4, 11))
        self.assertEqual(d["steps"][1][1][0], 31)
        self.assertEqual(d["steps"][2][1][0], 15)
        d["steps"][1][1][0], d["steps"][2][1][0] = 15, 31
        with self.assertRaisesRegex(ValueError, "allocation"):
            verify(ids, d, "four_expand", 35, {32})
