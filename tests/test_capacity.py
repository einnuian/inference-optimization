"""A matched two- versus four-layer experiment never initializes from trained weights."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import os
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse.capacity import (
    INITIALIZATION,
    OPTIONS,
    PRIMARY,
    check_progress,
    choose,
    configure,
    deepen,
    expected_counts,
    key_for,
    rank,
    winner,
)
from training.reuse.compact import Compact, Config
from training.reuse.diagnostic import read_compact
from training.reuse.overlap import OverlapDraft, backward_turn
from training.reuse.recipe_runs import signatures
from training.reuse.selection import FEATURES
from training.reuse.supervision import distill
from training.reuse.train import validate_recipe
from test_compact import Frozen, ROW, TOY
from test_paired import row, write


def plan(name):
    scores = {k: [50, 10, 35] for k in OPTIONS}
    scores[name] = [51, 11, 35]
    return dict(
        parent=name,
        scores=scores,
        panel=FEATURES,
        windows=128,
        replay="2" * 64,
        weights="1" * 64,
        init=INITIALIZATION.copy(),
    )


def recipe(name):
    return (signatures(2304) | signatures(2304, repeated=True))[name]


def large_spec(name):
    return dict(
        recipe(name),
        capacity=plan(name),
        model=asdict(Config(layers=4)),
        sampler="matched",
        chunk=64,
        selection=FEATURES,
        gpu="A6000|l40|l40s",
        release="f" * 40,
    )


def opt(name):
    mode, cap, rule = OPTIONS[name]
    return NS(
        gpu="A6000",
        mode=mode,
        anchors=cap,
        sampler="matched",
        revisit=rule,
        chunk=64,
        features="f",
        limit=2304,
        capacity=plan(name),
    )


class TestDepth(unittest.TestCase):
    def test_identity_and_gradient_path(self):
        for cls in (Compact, OverlapDraft):
            torch.manual_seed(42)
            small = cls(TOY)
            rng = torch.get_rng_state()
            big = deepen(deepcopy(small))
            self.assertEqual(big.c.layers, 4)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            with self.assertRaises(ValueError):
                deepen(big)
            for k, v in small.named_parameters():
                torch.testing.assert_close(v, big.state_dict()[k], atol=0, rtol=0)
            target = Frozen()
            inputs = (torch.randn(12, 16), torch.tensor([0, 2, 6, 12]), torch.randn(4, 12))
            initial = small(*inputs).detach()
            for dtype in (torch.float32, torch.bfloat16):
                with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
                    torch.testing.assert_close(small(*inputs), big(*inputs), atol=0, rtol=0)

            def step(net):
                net.zero_grad(set_to_none=True)
                if cls == OverlapDraft:
                    return backward_turn(net, target, ROW, [0, 2, 3], 1, chunk=2)[0]
                loss, _ = distill(net, target, ROW, [0, 2, 3], "prefix")
                loss.backward()
                return loss.detach()

            torch.testing.assert_close(step(small), step(big), atol=0, rtol=0)
            for name, v in small.named_parameters():
                torch.testing.assert_close(
                    v.grad, dict(big.named_parameters())[name].grad, atol=0, rtol=0
                )
            for layer in big.mixers[2:]:
                for v in (layer.out, layer.down):
                    self.assertEqual(v.weight.count_nonzero().item(), 0)
                    self.assertGreater(v.weight.grad.norm().item(), 0)
                self.assertEqual(layer.query.weight.grad.norm().item(), 0)
            torch.optim.AdamW(big.parameters(), lr=4e-4).step()
            self.assertFalse(torch.equal(initial, big(*inputs)))
            step(big)
            for layer in big.mixers[2:]:
                for v in layer.parameters():
                    self.assertTrue(torch.isfinite(v.grad).all())
                    self.assertGreater(v.grad.norm().item(), 0)

    def test_selection_uses_only_the_original_windows(self):
        with TemporaryDirectory() as tmp:
            panel = Path(tmp) / "panel"
            replay = Path(tmp) / "replay"
            panel.mkdir()
            replay.mkdir()
            data = [row(i, i, panel="selection" if i < 128 else "additional") for i in range(384)]
            receipt = write(panel, data)
            ordered = list(PRIMARY)
            for best_extra in (ordered[0], ordered[-1]):
                samples = deepcopy(data)
                for i, r in enumerate(samples):
                    good = r["models"]["dspark"]
                    miss = r["models"]["new"]
                    preferred = ordered[1] if i < 128 else best_extra
                    r["models"] = {k: good if k == preferred else miss for k in ordered}
                write(replay, samples, receipt)
                file = replay / "complete.json"
                m = json.loads(file.read_text())
                m["revisions"] = {k: str(j + 1) * 64 for j, k in enumerate(ordered)}
                file.write_text(json.dumps(m))
                with patch("training.reuse.capacity.FEATURES", receipt):
                    p = choose(panel, replay)
                    self.assertEqual(winner(p), ordered[1])
                    self.assertEqual(p["scores"][ordered[1]], [384, 128, 128])
                    self.assertEqual(p["scores"][best_extra], [0, 0, 0])
                    self.assertEqual(p["weights"], "2" * 64)
                    self.assertEqual(p["replay"], sha_file(file))
                    configure(
                        NS(
                            features=panel,
                            capacity_replay=replay,
                            gpu="L40",
                            limit=2304,
                            sampler="matched",
                            chunk=64,
                            anchors=64,
                            revisit=None,
                        )
                    )
                with self.assertRaises(ValueError):
                    choose(panel, replay)

    def test_ties_are_fixed_and_unpaired_scores_fail(self):
        scores = {k: [50, 10, 35] for k in reversed(PRIMARY)}
        self.assertEqual(rank(scores), "prefix-2304")
        second, third = list(PRIMARY)[1:]
        scores[second] = [50, 11, 34]
        self.assertEqual(rank(scores), second)
        scores[third] = [50, 11, 35]
        self.assertEqual(rank(scores), third)
        for bad in ([50, 22, 33], [11, 0, 2], [135, 0, 135], [180, 50, 12]):
            with self.assertRaises(ValueError):
                rank(dict(scores, **{third: bad}))
        del scores[third]
        with self.assertRaises(ValueError):
            rank(scores)
        with self.assertRaises(ValueError):
            key_for("prefix-2048")

    def test_registered_recipes_and_training_totals(self):
        for name in OPTIONS:
            validate_recipe(opt(name))
            a = opt(name)
            a.anchors = 512 if a.anchors == 64 else 64
            with self.assertRaises(ValueError):
                validate_recipe(a)
            starts, labels = expected_counts(name)
            progress = dict(anchors=starts, rows=labels, step=2304, validated=2304)
            check_progress(name, progress)
            for key in ["rows", "validated", "step"] + (
                ["anchors"] if name.startswith("overlap") else []
            ):
                with self.assertRaises(ValueError):
                    check_progress(name, dict(progress, **{key: progress[key] - 1}))
            for key, v in [
                ("init", {}),
                ("weights", ""),
                ("panel", "new"),
                ("parent", "old"),
                ("windows", 256),
            ]:
                with self.assertRaises(ValueError):
                    winner(dict(plan(name), **{key: v}))

    def test_recover_weights_and_validate_the_reference(self):
        with TemporaryDirectory() as tmp:
            ck = Path(tmp) / "fixed.pt"
            for n in OPTIONS:
                spec = large_spec(n)
                cls = Compact if spec["mode"] == "prefix" else OverlapDraft
                net = deepen(cls(TOY))
                state = dict(model=net.state_dict(), signature=spec, best=dict(step=2304))
                torch.save(state, ck)
                with patch("training.reuse.diagnostic." + cls.__name__, side_effect=lambda: cls(TOY)):
                    key, model, h = read_compact(ck)
                self.assertEqual((key, h), (key_for(n), sha_file(ck)))
                self.assertEqual(model.c.layers, 4)
                for k, v in net.state_dict().items():
                    torch.testing.assert_close(model.state_dict()[k], v.bfloat16(), atol=0, rtol=0)
                for change in (
                    dict(model=asdict(Config())),
                    dict(batch=16),
                    dict(seed=7),
                    dict(anchors=128),
                    dict(selection="new"),
                    dict(order="other"),
                ):
                    torch.save(dict(state, signature=dict(spec, **change)), ck)
                    with patch("training.reuse.diagnostic." + cls.__name__, side_effect=lambda: cls(TOY)):
                        with self.assertRaises(ValueError):
                            read_compact(ck)

    def test_real_dimensions_at_initialization(self):
        for kind, counts in ((Compact, (68254720, 95521792)), (OverlapDraft, (68258945, 95526017))):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                m = kind()
                v = [torch.randn(33, 4096) for _ in m.c.taps]
                anchors = torch.tensor([0, 1, 16, 32, 33])
                embeddings = torch.randn(len(anchors), 4096)

                @torch.inference_mode()
                def run(m, mixed):
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
                        h = m(m.memory(v), anchors, embeddings)
                        outputs = (h, m.correction(embeddings))
                        if kind is OverlapDraft:
                            previous = m.previous(embeddings)[:, None].expand(-1, 7, -1)
                            outputs += (m.confidence_logits(h, previous),)
                        return outputs

                self.assertEqual(sum(p.numel() for p in m.parameters()), counts[0])
                original = [run(m, mixed) for mixed in (False, True)]
                deepen(m)
                self.assertEqual(sum(p.numel() for p in m.parameters()), counts[1])
                for fp, reference in zip((False, True), original):
                    torch.testing.assert_close(reference, run(m, fp), atol=0, rtol=0)
                del m

    @patch.dict(os.environ, REUSE_COMMIT="f" * 40)
    def test_restart_keeps_the_selected_training_plan(self):
        from training.reuse import train

        torch.manual_seed(457)
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([2, 1]))] * 2, torch.tensor([7]), torch.tensor([2, 6]))]
        append = train.append

        def pause(log, line):
            append(log, line)
            if "train" in line and line["step"] == 1:
                train.request_stop()

        def run(path, sha):
            a = opt("overlap-matched-64-2304")
            a.gpu = "cpu"
            a.limit = 2
            a.out = path
            a.capacity["replay"] = sha
            return train.train(a, target, [ROW] * 16, [], dict(slurm="tiny"))

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            patch.object(train, "OverlapDraft", side_effect=lambda: OverlapDraft(TOY)),
            patch.object(train, "selection_panel", return_value=panel),
            patch.object(train, "MILESTONES", (0, 2)),
            patch.object(train, "STOP", False),
            patch("training.reuse.capacity.check_progress") as final_check,
        ):
            left, right = [Path(tmp) / k for k in ("direct", "restart")]
            left.mkdir()
            right.mkdir()
            run(left, "1" * 64)
            with patch.object(train, "append", side_effect=pause), self.assertRaises(SystemExit) as end:
                run(right, "1" * 64)
            self.assertEqual(end.exception.code, 75)
            train.STOP = False
            with self.assertRaisesRegex(RuntimeError, "different inputs"):
                run(right, "2" * 64)
            run(right, "1" * 64)
            self.assertEqual(final_check.call_count, 2)
            direct, resumed = [
                torch.load(p / "last.pt", weights_only=True, map_location="cpu") for p in (left, right)
            ]
            self.assertEqual(resumed["signature"]["model"]["layers"], 4)
            self.assertEqual(resumed["signature"]["capacity"]["replay"], "1" * 64)
            self.assertEqual(resumed["progress"], direct["progress"])
            torch.testing.assert_close(resumed["model"], direct["model"], atol=0, rtol=0)
            torch.testing.assert_close(resumed["optimizer"], direct["optimizer"], atol=0, rtol=0)
