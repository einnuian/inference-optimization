"""Verify a forced graph switch under both attention cache lengths."""
from unittest import TestCase
from unittest.mock import patch

import torch

from test_temperature import Toy, Target, bridge
from training.reuse import forecast_checks as checks
from training.reuse.forecast_graph import RequestVocabulary, VocabularyPass


class CheckProjection(TestCase):
    @torch.inference_mode()
    def test_full_and_packed_share_an_independent_history(self):
        torch.manual_seed(472)
        net = Target(Toy().eval().requires_grad_(False))
        parts = net.model, bridge(net.model)
        reference = VocabularyPass(parts, "dspine", checks.LONG, net, 168)
        reference.pack = None
        order = torch.randperm(41)[:38]
        runners = {r: RequestVocabulary(parts, net, 168, order, 29, r, reserve=8, context=4, capture=False)
                   for r in ("fixed", "first", "combined")}
        for n in checks.LENGTHS:
            ids = torch.randint(41, (1, n+sum(checks.ADVANCES)+1))
            states = net(ids).hidden_states
            data = checks.forced(reference, runners, order, ids, states, n, reserve=8, context=4)
            self.assertEqual(len(data), 12)
            self.assertEqual([r["projected"] for r in data], [29, 41, 41]+[29]*9)
            self.assertTrue(all(r["max_error"] < 1e-4 for r in data))
            with self.assertRaises(ValueError):
                checks.forced(reference, runners, order, ids[:, :-1], states, n, reserve=8, context=4)
        with patch.object(runners["combined"].pack, "freeze", lambda *a: None):
            with self.assertRaises(ValueError):
                checks.forced(reference, runners, order, ids, states, n, reserve=8, context=4)

    def test_validate_coverage_switches_and_numerical_evidence(self):
        rows = []
        for n in checks.LENGTHS:
            for j in range(4):
                for r, size in checks.POLICIES.values():
                    actual = 151936 if j == 0 and r != "fixed" else size
                    rows.append(dict(prefix=n, step=j, anchor=n+sum(checks.ADVANCES[:j+1]), rule=r,
                                     size=size, projected=actual, scores=23*actual, different=0,
                                     mean_error=0., max_error=0., changed_sets=0, same_full_tree=True))
        checks.validate(rows)
        for item in (rows[:-1], rows[::-1]):
            with self.assertRaises(ValueError):
                checks.validate(item)
        for key, value in (("projected", 8192), ("max_error", float("nan")), ("different", 6),
                           ("same_full_tree", False), ("anchor", 6), ("changed_sets", 24)):
            bad = [r.copy() for r in rows]
            bad[1][key] = value
            with self.assertRaises(ValueError, msg=key):
                checks.validate(bad)
