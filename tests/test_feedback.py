"""Verify each observation against exhaustive, completely visible paired advances."""
from itertools import product
import unittest

import torch

from training.reuse.feedback import Feedback, POLICIES, evaluate, route, stopping_limits
from training.reuse.full_grid import grid
from training.reuse.route_study import limits


def chain(start, length):
    return {(k, start+k): k+1 for k in range(length)}


class Observation(unittest.TestCase):
    def test_later_credit_uses_actual_tokens(self):
        f = Feedback(5)
        # Only the competing tree contains token 12 after token 11.
        f.observe((chain(11, 1), chain(11, 4)), 0, [11, 12], False)
        self.assertEqual((f.credit, f.votes, f.delayed, f.choose("credit")), (1, 1, 0, 1))
        # Tokens 13 and 14 now extend that path, across two distinct new calls.
        f.observe(({}, {}), 1, [13], False)
        self.assertEqual((f.credit, f.votes, f.delayed), (2, 1, 1))
        f.observe(({}, {}), 1, [14], False)
        self.assertEqual((f.credit, f.votes, f.delayed), (3, 1, 2))
        f.observe(({}, {}), 1, [15], True)
        self.assertEqual(f.pending, [])

    def test_exhaustive(self):
        # All possible pairs of progress vectors on a four-token suffix.
        n = 4
        vectors = list(product(*(range(1, n-i+1) for i in range(n))))
        for a, b in product(vectors, repeat=2):
            arms = a, b
            edges = [(chain(i+1, a[i]-1), chain(i+1, b[i]-1)) for i in range(n)]
            for policy in POLICIES:
                result = route(policy, list(range(n+1)), n, arms, edges)
                i, trace = 0, []
                while i < n:
                    # Independently cap all gains using only the revealed length.
                    d = [min(b[k], i-k+1)-min(a[k], i-k+1) for k in trace]
                    total = sum(d)
                    selected = dict(original=False, half=True, credit=total > 0,
                                    half_ties=total >= 0, reverse=total < 0,
                                    vote=sum((x > 0)-(x < 0) for x in d) > 0,
                                    progress=2*i < len(trace)*(n+1))[policy]
                    trace.append(i)
                    i += arms[int(selected)][i]
                self.assertEqual(len(trace), result["calls"])

    def test_trailing_match_and_bonus(self):
        for j in (0, 1):
            state = Feedback(3)
            state.observe((chain(11, 1), chain(11, 2)), j, [11, 12], True)
            self.assertEqual((state.credit, state.votes), (0, 0))
        state = Feedback(3)
        state.observe((chain(3, 3), chain(3, 1)), 0, [3, 4, 5, 6], False)
        self.assertEqual((state.credit, state.votes), (-2, -1))
        self.assertFalse(state.pending)

    def test_identical_emissions_hide_the_future(self):
        for extra in ((), (13,), (13, 14)):
            f = Feedback(5)
            f.observe((chain(11, 1), chain(11, 2+len(extra))), 0, [11, 12], False)
            self.assertEqual((f.credit, f.votes), (1, 1))
        with self.assertRaises(ValueError):
            Feedback(4).observe((chain(1, 2), {}), 0, [1], False)
        with self.assertRaises(ValueError):
            Feedback(4).observe(({}, {}), 0, [1, 2], False)

    def test_earlier_starts_can_skip_a_bad_restart(self):
        self.assertEqual(stopping_limits([2, 3, 1, 1]), (2, 2))
        self.assertEqual(stopping_limits([3, 1, 1]), (1, 1))


class Replay(unittest.TestCase):
    def test_actual_packed_trees_and_reordered_candidates(self):
        rng = torch.Generator().manual_seed(19)
        for d in (7, 15, 31):
            n = 67
            ids = torch.rand(n, d, 16, generator=rng).argsort(-1)+101
            scores = torch.randn(n, d, 16, 16, generator=rng)*3
            answer = torch.randint(101, 118, (n+1,), generator=rng).tolist()
            table = grid(ids, scores, answer, d)
            bounds = limits(table, 128)
            rows = {x["policy"]: x for x in evaluate(table, answer, bounds)}
            self.assertEqual(set(rows), set(POLICIES))
            for name in ("original", "half"):
                self.assertEqual(rows[name]["calls"], bounds[name])
            for result in rows.values():
                self.assertEqual(result["calls"], bounds["original"]-result["saved"]+result["added"])
                self.assertGreaterEqual(result["calls"], result["hindsight"])
            with self.assertRaises(ValueError):
                list(evaluate(table, answer, dict(bounds, half=bounds["half"]+1)))
