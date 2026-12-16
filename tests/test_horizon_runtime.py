"""Recreate first-seven validation from a long continuation and its controls."""
import unittest

import torch

from test_compact import Frozen, TOY
from training.reuse.compact import Compact
from training.reuse.horizons import resize
from training.reuse.horizon_runtime import parity, probe, reconcile
from training.reuse.selection import validate_rollout


class Runtime(unittest.TestCase):
    def test_distinct_training_and_runtime_checks(self):
        row = dict(arm="seven", changed=0, chain_hits=7, direct_hits=7)
        self.assertTrue(parity([row])["exact"])
        for stale in (dict(row, changed=7, chain_hits=0), dict(row, changed=1), dict(row, chain_hits=6)):
            self.assertFalse(parity([row, stale])["exact"])
        for altered in (-1, 8, 0.0):
            with self.assertRaises(ValueError):
                parity([dict(row, changed=altered)])

    def test_reconstruct(self):
        torch.manual_seed(12)
        target = Frozen().bfloat16()
        parent = Compact(TOY).bfloat16().eval()
        long = resize(parent, 15)
        with torch.no_grad():
            long.positions[:7].add_(0.01)
        models = dict(parent=parent, seven=resize(parent, 7), fifteen=long, cropped=resize(long, 7))
        panel = [([torch.randn(n, TOY.target).bfloat16() for _ in TOY.taps], torch.tensor([3]), torch.arange(n))
                 for n in (1, 2, 4, 7)]
        results = list(probe(models, target, panel))
        def valid(k):
            return validate_rollout(models[k], target, panel, lambda: False)
        meta = dict(initial=dict(seven=valid("parent")), final={k: valid(k) for k in ("seven", "fifteen", "cropped")})
        report = reconcile(results, meta, 4)
        self.assertEqual(report["limited"]["direct_hits"], report["fifteen"]["direct_hits"])
        edited = [dict(r, changed=7, chain_hits=0) if r["arm"] == "seven" else r for r in results]
        self.assertFalse(reconcile(edited, meta, 4)["seven"]["exact"])
        with self.assertRaises(ValueError):
            reconcile(results[:-1], meta, 4)
        meta["final"]["seven"]["matched"] += 1
        with self.assertRaises(ValueError):
            reconcile(results, meta, 4)
