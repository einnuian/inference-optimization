"""Exercise private graph qualification and corrupt individual rows on CPU."""
from copy import copy, deepcopy
from itertools import combinations
import json
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from test_paired_decode import Bank
from training.reuse import private_checks as checks
from training.reuse.paired_qwen import PairedQwen


class Replay:
    block = PairedQwen.block

    def __init__(self, capacity):
        self.capacity = capacity
        self.banks = [Bank() for _ in range(4)]
        for bank in self.banks:
            bank.all_pos = torch.arange(capacity)
            bank.storage = torch.full((2, capacity, 2), float("nan"))
            bank.storage[0, 0, 0] = 0.
            bank.storage[1, -1, 0] = float("inf")
        self.calls = []
        self.skip = False
        self.corrupt = None
        self.buffers = {}

    def verify(self, blocks):
        owners = tuple(b.owner for b in blocks)
        self.calls.append(blocks)
        result = self.buffers.setdefault(owners, tuple(
            NS(logits=torch.empty(1, 32, 2), hidden_states=tuple(torch.empty(1, 32, 1)
                                                                for _ in range(3))) for _ in blocks))
        for b, out in zip(blocks, result, strict=True):
            cache = self.banks[b.owner].storage
            if not torch.isnan(cache[:, b.slots]).all():
                raise AssertionError("Each replay must poison every submitted row")
            rows = b.slots[:-1] if self.skip else b.slots
            cache[:, rows, 0] = b.tokens[0, :len(rows)].float()
            cache[:, rows, 1] = 0.
            out.logits[..., 0] = b.tokens+1
            out.logits[..., 1] = 0.
            for state in out.hidden_states:
                state.zero_()
        if self.corrupt:
            self.corrupt(self.banks, result)
        return result


def pair(capacity=128):
    baseline = Replay(capacity)
    grouped = copy(baseline)
    grouped.calls = []
    return baseline, grouped


def subset(engine, owners=(3, 0)):
    tree = checks._tree("chain", 17, "cpu")
    return [engine.block(i, torch.arange(32)[None]+i, 17+i, tree) for i in owners]


class PrivateChecks(TestCase):
    def test_scope_and_changed_replay(self):
        base, grouped = pair(checks.CAPACITY)
        records = checks.challenges(base, grouped, [torch.tensor([[i]]) for i in range(4)])
        checks.validate(json.loads(json.dumps(records)))
        groups = [g for n in range(1, 5) for g in combinations(range(4), n)]
        groups.extend([(3, 0), (2, 0, 3), (3, 1, 0, 2)])
        self.assertEqual([tuple(row["owners"]) for row in records], [g for g in groups for _ in range(2)])
        for engine in (base, grouped):
            for g, first, second in zip(groups, engine.calls[::2], engine.calls[1::2], strict=True):
                for i, a, b in zip(g, first, second, strict=True):
                    self.assertEqual((a.owner, b.owner), (i, i))
                    self.assertEqual((int(a.slots[0]), int(b.slots[0])), (checks.LENGTHS[i],)*2)
                    self.assertTrue((a.tokens != b.tokens).all())
                    self.assertEqual({int(a.depth.max()), int(b.depth.max())}, {5, 31})
                    self.assertFalse(torch.equal(a.visible, b.visible))
        for change in (dict(identical_logits=1), dict(identical_cache=False), dict(owners=[False]),
                       dict(replay=0.), dict(prefixes=[64]), dict(trees=["chain"]), dict(extra=True)):
            with self.assertRaises(ValueError):
                checks.validate([{**records[0], **change}, *records[1:]])
        for bad in (records[:-1], records[::-1], records+[records[-1]]):
            with self.assertRaises(ValueError):
                checks.validate(bad)

    def test_real_cursor_and_unwritten_nan_and_infinity(self):
        base, grouped = pair()
        blocks = subset(base)
        result = checks.checked_verify(base, grouped, blocks)
        self.assertIs(result, grouped.buffers[(3, 0)])
        for block, out in zip(blocks, result, strict=True):
            self.assertTrue(torch.equal(out.logits[..., 0], block.tokens+1))
            cache = base.banks[block.owner].storage
            self.assertTrue(torch.equal(cache[1, block.slots, 0], block.tokens[0]))
            self.assertTrue(torch.isinf(cache[1, -1, 0]))
            self.assertTrue(torch.isnan(cache[0, 1, 0]))

    def test_corruption_in_shared_singleton_output(self):
        for change in (
            lambda out: out.hidden_states[1].fill_(-0.),
            lambda out: out.logits[..., 1].fill_(-0.),
            lambda out: out.logits[..., 1].fill_(100.),
            lambda out: setattr(out, "logits", out.logits.double()),
            lambda out: setattr(out, "hidden_states", tuple(x.double() for x in out.hidden_states)),
            lambda out: setattr(out, "hidden_states", out.hidden_states[:-1]),
        ):
            base, grouped = pair()
            grouped.corrupt = lambda banks, result: change(result[0])
            with self.assertRaises((ArithmeticError, ValueError)):
                checks.checked_verify(base, grouped, subset(base, (3,)))

    def test_both_passes_reject_missing_writes_and_nonfinite_results(self):
        for i in (0, 1):
            engines = pair()
            engines[i].skip = True
            with self.assertRaises(ArithmeticError):
                checks.checked_verify(*engines, subset(engines[0]))
        for change in (lambda banks, result: result[0].hidden_states[-1].fill_(float("inf")),
                       lambda banks, result: result[0].logits.fill_(float("nan")),
                       lambda banks, result: banks[3].storage[0, 20].fill_(float("inf"))):
            base, grouped = pair()
            base.corrupt = grouped.corrupt = change
            with self.assertRaises(ArithmeticError):
                checks.checked_verify(base, grouped, subset(base))

    def test_foreign_prefix_suffix_and_inactive_writes(self):
        for i in (0, 1):
            for owner, slot in ((3, 0), (3, 52), (2, 20), (0, 49)):
                engines = pair()
                engines[i].corrupt = lambda banks, result: banks[owner].storage[0, slot, 0].fill_(-0.)
                with self.assertRaises(ArithmeticError):
                    checks.checked_verify(*engines, subset(engines[0]))
        for change in (lambda banks, result: banks[3].storage[0, 20, 1].fill_(-0.),
                       lambda banks, result: banks[3].storage[:, 20:52].copy_(banks[0].storage[:, 17:49])):
            base, grouped = pair()
            grouped.corrupt = change
            with self.assertRaises(ArithmeticError):
                checks.checked_verify(base, grouped, subset(base))

    def test_bad_banks_owners_and_slots_fail_before_replay(self):
        base, grouped = pair()
        with self.assertRaises(ValueError):
            checks.checked_verify(base, deepcopy(grouped), subset(base))
        with self.assertRaises(ValueError):
            checks.checked_verify(base, grouped, subset(base, (1, 1)))
        blocks = subset(base)
        blocks[0].slots = blocks[0].slots.flip(0)
        with self.assertRaises(ValueError):
            checks.checked_verify(base, grouped, blocks)
        base.banks[1].storage = base.banks[3].storage
        with self.assertRaises(ValueError):
            checks.checked_verify(base, grouped, subset(base))
        self.assertEqual(base.calls, [])
