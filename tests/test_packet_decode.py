"""Check one and four arrivals, tree commits, serial baselines and timestamps."""
from itertools import count
from types import SimpleNamespace as NS
import unittest

import torch

from test_paired_decode import Bank, Engine, Script
from training.reuse.packet_decode import generate, measure
from training.reuse.packet_layout import LAYOUTS


def system():
    engine = Engine()
    engine.banks = [Bank() for _ in range(4)]
    prompts = [torch.tensor([x]) for x in ([1, 7, 29], [31], [6], [5, 20])]
    return engine, prompts


class Chain:
    def __init__(self, n):
        self.n = n
        self.model = NS(c=NS(taps=(0,), window=32))

    def begin(self, ids, y, pos, n):
        self.committed = n
        self.features = y.hidden_states[1][0, :, 0].tolist()

    def append_raw(self, features, n):
        self.committed += n
        self.features.extend(features[0][:, 0].tolist())

    def propose(self, tokens, i):
        if not self.features == tokens[0, :i].tolist():
            raise ValueError("Sibling history leaked into future context")
        return NS(ids=(tokens[:, i:i+1]+torch.arange(1, self.n+1))%64), False


class Branch(Chain):
    def __init__(self):
        super().__init__(31)
        self.reference = Script(31)
        self.refiner = self.reference.refiner
        self.rewrites = 0

    def begin(self, ids, y, pos, n):
        super().begin(ids, y, pos, n)
        self.reference.begin(ids, y, pos, n)

    def propose(self, tokens, i):
        if not self.features == tokens[0, :i].tolist():
            raise ValueError("Selected sibling path differs from the answer")
        return self.reference.propose(tokens, i)

    def rewrite_tree(self, history, ids, tree):
        self.rewrites += 1
        if len(history) != self.committed+1:
            raise ValueError("Only committed tokens and the anchor may enter a rewrite")
        return ids, tree


def drafter(shape):
    n, routed = shape
    if n == 1:
        return None
    return Branch() if routed else Chain(n-1)


class TestPackets(unittest.TestCase):
    def test_each_active_subset_and_completed_owner(self):
        for shape in LAYOUTS:
            e, inputs = system()
            ds = [drafter(shape) for _ in inputs]
            first, last = [], []
            pairs, calls = generate(e, inputs, ds, shape, 44, {32}, audit=True,
                                    first=first.append, finished=last.append)
            self.assertEqual(first, [0, 1, 2, 3])
            self.assertEqual(sorted(last), first)
            self.assertEqual(last[0], 1)
            self.assertEqual(calls, len(e.widths))
            self.assertEqual(calls, max(len(x[1]) for x in pairs))
            self.assertTrue(all(1 not in {k[0] for k in q} for q in e.widths))
            for i, (a, b) in enumerate(pairs):
                self.assertEqual(a, list(range(int(inputs[i][0, -1])+1, 33)))
                alone, n = generate(system()[0], inputs[i:i+1], [drafter(shape)], shape,
                                    44, {32}, audit=True)
                self.assertEqual(alone, [(a, b)])
                self.assertEqual(n, len(b))
                if shape[1]:
                    self.assertEqual(ds[i].rewrites, n)

    def test_first_token_and_clock(self):
        for cap in (1, 11):
            engine, x = system()
            sync, clock = [], count(100)
            out = measure(engine, x, [None]*4, (1, False), cap, {32},
                          clock=lambda: next(clock), sync=lambda: sync.append(True))
            self.assertEqual(len(sync), 2)
            self.assertEqual(out["calls"], cap-1)
            self.assertEqual(out["seconds"], 9)
            for f, r in zip(out["first"], out["ready"], strict=True):
                self.assertLess(f, r)
                self.assertLess(r, out["seconds"])

    def test_registration(self):
        e, x = system()
        for ds, layout in [([None]*2, (1, False)), ([Chain(7)]*4, (8, False)),
                           ([None]*4, (32, True)), ([None]*4, (2, False)),
                           ([Chain(15) for _ in x], (8, False))]:
            with self.assertRaises(ValueError):
                generate(e, x[:len(ds)], ds, layout, 12, {32})
