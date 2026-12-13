"""Check prefix visibility and the alignment control independently of training."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

from training.reuse.compact import Compact, CompactDraft, Config
from training.reuse.compact_graph import CapturedCompact
from training.reuse.continuation import Continuation, RULES, weights
from training.reuse.supervision import distill
from training.reuse.train import validate_recipe

try:
    from test_compact import Frozen, TOY, ROW
except ImportError:
    from .test_compact import Frozen, TOY, ROW


class ContinuationTests(unittest.TestCase):
    def test_alignment_by_hand(self):
        s = torch.tensor([[[8., 4., 2., 1.]]]).expand(2, 4, 4)
        mask = torch.tensor([[True]*4, [False, False, True, True]])
        a, b = (weights(s, mask, rule) for rule in RULES)
        for j in range(3):
            torch.testing.assert_close(a[0, j, j+1:], s[0, j, :3-j].softmax(0))
            torch.testing.assert_close(b[0, j, j+1:], s[0, j, j+1:].softmax(0))
        self.assertTrue(torch.equal(a > 0, b > 0))
        self.assertEqual(a[0, 3].sum().item(), 0)
        self.assertEqual(a[1, 0, 3], 1.)
        self.assertEqual(a[1, 1:].sum().item(), 0)
        self.assertEqual(b[1, 1:].sum().item(), 0)

    def test_same_initialization_and_no_future_read(self):
        for rule in RULES:
            torch.manual_seed(42)
            ref = Compact(TOY)
            torch.manual_seed(42)
            m = Continuation(rule, TOY)
            for name, v in ref.state_dict().items():
                self.assertTrue(torch.equal(m.state_dict()[name], v))
            features = [torch.randn(12, 12, requires_grad=True) for _ in TOY.taps]
            ids = torch.tensor([0, 1, 2, 7])
            anchor = torch.randn(4, TOY.target)
            y = m(m.memory(features), ids, anchor)
            self.assertTrue(torch.equal(y, ref(ref.memory(features), ids, anchor)))
            with torch.no_grad():
                m.gate.weight.fill_(.3)
            y = m(m.memory(features), ids, anchor)
            g = torch.autograd.grad(y[-1].sum(), features)
            for v in g:
                self.assertTrue(torch.isfinite(v).all())
                self.assertEqual(v[:3].abs().sum(), 0.)
                self.assertEqual(v[7:].abs().sum(), 0.)
            for i, start in enumerate(ids.tolist()):
                other = [v.clone().detach() for v in features]
                for v in other:
                    v[start:].normal_()
                u = m(m.memory(other), ids, anchor)
                self.assertTrue(torch.equal(y[i], u[i]))

    def test_updates_and_graph_agree(self):
        for rule in RULES:
            torch.manual_seed(42)
            m, net = Continuation(rule, TOY), Frozen().bfloat16()
            opt = torch.optim.AdamW(m.parameters(), lr=.002)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss, _ = distill(m, net, ROW, [0, 1, 2, 3], "prefix")
                loss.backward()
                self.assertTrue(all(p.grad is None for p in net.parameters()))
                opt.step()
            for mod in [m.key, m.query, m.gate]:
                self.assertGreater(mod.weight.grad.abs().sum(), 0.)
            m.eval().bfloat16()
            ids = torch.tensor([[2, 1, 5, 10, 11, 4, 5]])
            graph = CapturedCompact(m, net, "graph-7")
            draft = CompactDraft(m, net, "fresh")
            for start in (6, 2, 4):
                state = net.model(ids[:, :start])
                for d in (graph, draft):
                    d.begin(ids, state, None, start)
                self.assertTrue(torch.equal(graph.propose(ids, start)[0].ids, draft.propose(ids, start)[0].ids))

    def test_fixed_exposure(self):
        args = dict(mode="prefix", continuation="aligned", sampler="matched", chunk=64,
                    limit=256, anchors=64, gpu="cpu", features="panel")
        for changes in ({}, dict(continuation="same-row"), dict(gpu="L40", limit=2304)):
            validate_recipe(NS(**(args | changes)))
        for changes in (dict(features=None), dict(anchors=512), dict(sampler="spread"),
                        dict(continuation="unknown"), dict(gpu="H100", limit=2304),
                        dict(limit=2304), dict(mode="overlap"), dict(dspark_recipe=True)):
            with self.assertRaises(ValueError):
                validate_recipe(NS(**(args | changes)))

    def test_replay_checks_exposure_and_restores_correct_rule(self):
        from training.reuse.diagnostic import read_compact
        from training.reuse.revisit import ORIGINAL
        from training.reuse.selection import FEATURES
        from training.reuse.train import DATA_SHA, TARGET
        sig = dict(mode="prefix", seed=42, steps=2304, limit=256, batch=8, gpu="cpu",
                   sampler="matched", chunk=64, anchors=64, continuation="aligned",
                   data=DATA_SHA, teacher=TARGET, order=ORIGINAL, selection=FEATURES,
                   model=asdict(Config()))
        record = dict(step=256, validated=256, rows=897637, anchors=129260, tokens=3235040)
        model = Continuation("aligned", TOY)
        with TemporaryDirectory() as d, patch("training.reuse.continuation.Continuation",
                                             side_effect=lambda rule: Continuation(rule, TOY)):
            path = Path(d)/"fixed-0256.pt"
            ck = dict(signature=sig, model=model.state_dict(), best=dict(step=256))
            torch.save(ck, path)
            receipt = dict(signature=sig, progress=record)
            name, net, _ = read_compact(path, receipt=receipt)
            self.assertEqual((name, net.rule), ("prefix-aligned-64-256", "aligned"))
            record["rows"] -= 1
            with self.assertRaises(ValueError):
                read_compact(path, receipt=receipt)
            for key, value in (("sampler", "spread"), ("order", "different"), ("limit", 2304)):
                torch.save(ck | dict(signature=sig | {key: value}), path)
                with self.assertRaises(ValueError):
                    read_compact(path)
