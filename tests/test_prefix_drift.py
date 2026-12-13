"""Separate input geometry, cache use and the identity of later tokens."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from test_compact import Frozen, TOY
from training.reuse.compact import Compact, CompactDraft
from training.reuse.prefix_drift import compare, contrast, difference, guard, propose


class PrefixDriftTests(TestCase):
    def setUp(self):
        self.prefix = torch.tensor([1, 2, 3, 4, 5, 6, 7])
        self.previous = torch.tensor([7, 3, 2, 1])

    def test_cache_and_sequence_length_are_independent(self):
        teacher = Frozen()
        calls = []

        def record(input_ids, use_cache, **kwargs):
            calls.append((input_ids[0].tolist(), use_cache))
            return teacher.model(input_ids)

        values = guard(NS(model=record), self.prefix, self.previous, cfg=TOY)
        short = self.prefix[:-1].tolist()
        long = short+self.previous.tolist()
        self.assertEqual(calls, [(short, False), (short, True), (long, False), (long, True),
                                 (short+[8, 4, 3, 2], True)])
        for out in values.values():
            self.assertTrue(all(t.shape == (4, TOY.target) for t in out))
            for a, b in zip(values["short"], out, strict=True):
                torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            guard(teacher, self.prefix, self.previous[1:], cfg=TOY)

    def test_sensitive_to_future_content_with_an_intentionally_invalid_teacher(self):
        def leaky(input_ids, **kwargs):
            states = input_ids.float().sum().expand(1, len(input_ids[0]), TOY.target)
            return NS(hidden_states=(states,)*3)
        v = guard(NS(model=leaky), self.prefix, self.previous, cfg=TOY)
        rows = []
        contrast(rows, "selection", 1, "changed", v["long_cache"], v["replaced"], layers=TOY.taps)
        self.assertEqual([r["changed"] for r in rows], [48, 48])
        self.assertEqual(rows[0]["max_abs"], 4.)
        self.assertEqual(rows[0]["squared"], 48*16.)
        with self.assertRaises(ValueError):
            difference(torch.ones(2, 3), torch.ones(2, 1))
        with self.assertRaises(ValueError):
            difference(torch.ones(2, 3), torch.full((2, 3), float("nan")))

    def test_recompute_decisions_before_comparing_with_reference(self):
        teacher = Frozen()
        values = guard(teacher, self.prefix, self.previous, cfg=TOY)
        draft = CompactDraft(Compact(TOY).eval(), teacher, "fresh")
        first = self.prefix[-1:]
        left = propose(draft, values["short"], first)
        right = propose(draft, values["long_cache"], first)
        row = compare(left, right, left[0][:6])
        self.assertEqual(row["positions_same"], 7)
        self.assertEqual(row["paths_same"], 31)
        self.assertEqual(row["new_chain"], 6)
        self.assertEqual(row["old_tree"], row["new_tree"])
