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
from training.reuse.continuation import Continuation, RULES, VARIANTS, weights
from training.reuse.supervision import distill
from training.reuse.train import validate_recipe

try:
    from test_compact import Frozen, TOY, ROW
except ImportError:
    from .test_compact import Frozen, TOY, ROW


class ContinuationTests(unittest.TestCase):
    def test_dense_gpu_training_and_replay_require_full_exposure(self):
        from training.reuse.continuation import DENSE_GPUS, DENSE_POOL, restore
        from training.reuse.revisit import ORIGINAL
        from training.reuse.selection import FEATURES
        progress = dict(step=2304, validated=2304, anchors=7639710, rows=53198004, tokens=28875903)
        for rule in ("same-row", "adapter"):
            args = dict(mode="prefix", continuation=rule, sampler="matched", chunk=64,
                        limit=2304, anchors=512, features="selection")
            for gpu in DENSE_GPUS:
                validate_recipe(NS(**args, gpu=gpu))
                for change in (dict(limit=256), dict(continuation="aligned"), dict(features=None),
                               dict(sampler="spread"), dict(init_seed=43)):
                    with self.assertRaises(ValueError):
                        validate_recipe(NS(**(args | change), gpu=gpu))
            spec = dict(args, gpu=DENSE_POOL, selection=FEATURES, seed=42, order=ORIGINAL,
                        batch=8, steps=2304)
            with patch("training.reuse.continuation.Continuation", side_effect=lambda r: Continuation(r, TOY)):
                self.assertEqual(restore(spec, progress).rule, rule)
                for key in progress:
                    with self.assertRaises(ValueError):
                        restore(spec, progress | {key: progress[key]-1})
                for change in (dict(anchors=64), dict(gpu="cpu"), dict(limit=256)):
                    with self.assertRaises(ValueError):
                        restore(spec | change, progress)

    def test_chunked_gradient_for_both_dense_architectures(self):
        from copy import deepcopy
        from training.reuse.supervision import backward_prefix
        teacher = Frozen()
        row = dict(ROW, completion_ids=ROW["completion_ids"] * 129)
        for rule in ("same-row", "adapter"):
            torch.manual_seed(42)
            model = Continuation(rule, TOY)
            with torch.no_grad():
                model.gate.weight.fill_(.25)
            other = deepcopy(model)
            cuts = list(range(512))
            loss, expected = distill(model, teacher, row, cuts, "prefix")
            (loss/8).backward()
            actual = backward_prefix(other, teacher, row, cuts, 8, 64)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            for name, p in model.named_parameters():
                torch.testing.assert_close(other.get_parameter(name).grad, p.grad,
                                           rtol=1e-5, atol=2e-7, msg=name)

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
        for rule in VARIANTS:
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
        for rule in VARIANTS:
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
        for changes in ({}, dict(continuation="same-row"), dict(continuation="adapter"),
                        dict(gpu="L40", limit=2304)):
            validate_recipe(NS(**(args | changes)))
        for changes in (dict(features=None), dict(anchors=512), dict(sampler="spread"),
                        dict(continuation="unknown"), dict(gpu="H100", limit=2304),
                        dict(limit=2304), dict(mode="overlap"), dict(dspark_recipe=True)):
            with self.assertRaises(ValueError):
                validate_recipe(NS(**(args | changes)))

    def test_adapter_has_identical_parameters_and_only_sees_compressed_states(self):
        torch.manual_seed(42)
        history = Continuation("same-row", TOY)
        torch.manual_seed(42)
        adapter = Continuation("adapter", TOY)
        self.assertEqual(history.state_dict().keys(), adapter.state_dict().keys())
        for k, v in history.state_dict().items():
            self.assertTrue(torch.equal(v, adapter.state_dict()[k]))
        features = [torch.randn(8, TOY.target) for _ in TOY.taps]
        reduced = adapter.memory(features)
        self.assertEqual(reduced.size(1), TOY.width)
        self.assertTrue(torch.equal(history.memory(features)[:, :TOY.width], reduced))
        a = torch.tensor([4, 7])
        embeds = torch.randn(2, TOY.target)
        with torch.no_grad():
            adapter.gate.weight.normal_()
        x = adapter.mix(reduced, a, embeds)[0]
        latent = torch.nn.functional.silu(adapter.query(x))
        value = adapter.project(latent @ adapter.key.weight)
        value = torch.nn.functional.rms_norm(value, (TOY.target,), eps=1e-6)
        expected = adapter.final(adapter.project(x) + adapter.gate(x).tanh() * value)
        with patch("training.reuse.continuation.weights", side_effect=AssertionError):
            torch.testing.assert_close(adapter(reduced, a, embeds), expected)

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
