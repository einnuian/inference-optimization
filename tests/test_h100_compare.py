import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.reuse import h100_compare as hc


class Pairs(unittest.TestCase):
    def test_clusters_get_equal_weight(self):
        observations = [dict(family="a", possible=7, old=0, new=6)]*3
        observations.append(dict(family="b", possible=2, old=1, new=0))
        summary = hc.estimate(observations)
        self.assertEqual(summary["turns"], 4)
        self.assertEqual(summary["early_stops"], 1)
        self.assertEqual(summary["gain"]["families"], 2)
        self.assertEqual(summary["gain"]["mean"], 2.5)
        self.assertEqual(summary["gain"]["interval95"], [-1, 6])
        self.assertEqual(summary["first_gain"]["mean"], 0.)

    def test_same_inputs_and_early_stop(self):
        old = object()
        new = SimpleNamespace(c=SimpleNamespace(vocab=20))
        ref, pre = object(), object()
        prefix = [8, 4, 9]
        case = dict(prefix=hc.digest(prefix), size=3)
        calls = []

        def proposal(model, teacher, history, anchor):
            self.assertIs(teacher, ref)
            self.assertIs(history, pre)
            self.assertEqual(anchor.item(), 9)
            calls.append(model)
            anchor.fill_(0)
            return torch.tensor([2, 6 if model is new else 3, 4, 4, 4, 4, 4]), [(2,), (2, 6)]

        def window(model, teacher, ids, cap, fn):
            self.assertEqual((ids, cap), (prefix, 7))
            anchor = torch.tensor(ids[-1:])
            guess = fn(model, teacher, pre, anchor)
            self.assertEqual(anchor.item(), 9)
            return guess, [2, 6]

        with patch.object(hc, "candidates", side_effect=proposal):
            obs, = hc.compare(old, new, ref, [(case, prefix)], window)
        self.assertEqual(calls, [old, new])
        self.assertEqual((obs["old"], obs["new"], obs["possible"]), (1, 2, 2))
        with self.assertRaisesRegex(ValueError, "prefix"):
            hc.compare(old, new, ref, [(case, prefix[::-1])], window)

    def test_two_lengths_within_same_family(self):
        rows = []
        for family in range(16):
            for bucket in hc.ctx.LIMITS:
                case = dict(family=family, bucket=bucket, source=hc.ctx.CHAT)
                rows.append(dict(case=case, old=3, new=5 if bucket == 8192 else 2,
                                 old_tree=4, new_tree=5, possible=7))
        with patch.object(hc.ctx, "IDENTITY", hc.digest([r["case"] for r in rows])):
            result = hc.summarize(rows)["chat_long_minus_short_gain"]
            self.assertEqual(result["mean"], 3)
            self.assertEqual(result["families"], 16)
            with self.assertRaises(ValueError):
                hc.summarize(rows[::-1])

    @torch.inference_mode()
    def test_chain_matches_training_and_tree_has_31_valid_paths(self):
        from test_h100_models import Teacher, SMALL
        from training.reuse.compact import Compact
        from training.reuse.matched_compact import propose
        torch.manual_seed(42)
        teacher = Teacher().bfloat16().eval()
        model = Compact(SMALL).bfloat16().eval()
        for n in (1, 4, 11):
            pre = teacher.model(torch.arange(n)[None])
            anchor = torch.tensor([17])
            ids, paths = hc.candidates(model, teacher, pre, anchor)
            self.assertTrue(torch.equal(ids, propose(model, teacher, pre, anchor)))
            self.assertEqual(len(set(paths)), 31)
            self.assertTrue(all(len(x) <= 7 for x in paths))

    def test_impossible_hits_or_missing_family(self):
        with self.assertRaises(ValueError):
            hc.by_family([dict(old=3, new=6, possible=2, family="a")])
        with self.assertRaises(ValueError):
            hc.interval([0.])
