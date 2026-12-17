"""Test frozen-weight ablations and paired window comparisons."""
from unittest import TestCase

import torch

from training.reuse.compact import CompactDraft
from training.reuse.continuation import Continuation, RULES
from training.reuse.retrieval_probe import BASE, MODES, alternatives, score, summarize, verify

try:
    from test_compact import TOY, Frozen
except ImportError:
    from .test_compact import TOY, Frozen


def measurements(n):
    return dict.fromkeys(("chain", "base", "tree15", "tree31"), n)


HISTORY = "prefix-same-row-64-256"


class TestRetrievalProbe(TestCase):
    def test_interventions_by_hand(self):
        for rule in RULES:
            m = Continuation(rule, TOY)
            m.gate.weight.data.normal_()
            features = [torch.randn(10, TOY.target) for _ in TOY.taps]
            memory = m.memory(features)
            a = torch.tensor([0, 1, 3, 8])
            embed = torch.randn(4, TOY.target)
            results = alternatives(m, memory, a, embed)
            self.assertEqual(tuple(results), MODES)
            self.assertTrue(torch.equal(results["full"], m(memory, a, embed)))
            comp, late = memory.split([TOY.width, TOY.target], -1)
            x = m.mix(comp, a, embed)[0]
            base = m.project(x)
            self.assertTrue(torch.equal(results["off"], m.final(base)))
            for mode in ("mean", "latest"):
                y = torch.zeros_like(base)
                for i, anchor in enumerate(a.tolist()):
                    for j in range(TOY.slots):
                        start = max(0, anchor-TOY.window)+j+1
                        if start < anchor:
                            values = late[start:anchor]
                            y[i, j] = values[-1] if mode == "latest" else values.mean(0)
                expected = m.final(base + m.gate(x).tanh() * y)
                torch.testing.assert_close(results[mode], expected)
            changed = memory.clone()
            changed[8:].normal_()
            for k, v in alternatives(m, changed, a, embed).items():
                self.assertTrue(torch.equal(v, results[k]))

    def test_zero_gate_and_nested_tree(self):
        model, target = Continuation("aligned", TOY), Frozen()
        wrap = CompactDraft(model, target, "fresh")
        prev = torch.tensor([2])
        memory = model.memory([torch.randn(5, TOY.target) for _ in TOY.taps])
        variants = alternatives(model, memory, torch.tensor([5]), wrap.embed(prev))
        for z in variants.values():
            self.assertTrue(torch.equal(z, variants["full"]))
        r = score(wrap, prev, variants["full"], [3, 9, 5])
        self.assertTrue(0 <= r["tree15"] <= r["tree31"] <= 3)

    def test_validate_and_pair(self):
        rows = []
        for i in range(12):
            n = 1 if i == 0 else 2
            arm = {k: measurements(0 if k == "off" else n) for k in MODES}
            row = {HISTORY: arm, BASE: dict(full=measurements(1))}
            expected = {HISTORY: dict(hits=n, base_hits=n), BASE: dict(hits=1, base_hits=1)}
            verify(row, expected)
            with self.assertRaises(ValueError):
                verify(row, expected | {BASE: dict(hits=0, base_hits=1)})
            with self.assertRaises(ValueError):
                verify(row | {HISTORY: dict(full=measurements(n))}, expected)
            rows.append((i, n, row))
        comparison = summarize(rows, 200)
        def pick(metric, mode):
            return next(r for r in comparison if (r["metric"], r["model"], r["mode"])
                        == (metric, HISTORY, mode))

        self.assertEqual(pick("chain", "full")["reference"], BASE)
        self.assertEqual(pick("chain", "off")["reference"], HISTORY)
        self.assertEqual(pick("chain", "full")["total"], 23)
        self.assertEqual(pick("chain", "off")["worse"], 12)
        self.assertEqual(pick("both", "mean")["groups"], 11)
        self.assertEqual(pick("both", "full")["lower"], 1)
        self.assertEqual(pick("first", "off")["upper"], -1)
        self.assertEqual(pick("both", "mean")["gain"], 0)
        with self.assertRaises(ValueError):
            summarize(rows+rows)
        with self.assertRaises(ValueError):
            summarize([(1, 1, rows[-1][2])])
