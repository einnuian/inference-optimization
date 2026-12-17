"""Keep each draw, optimizer update and matched checkpoint auditable."""

from contextlib import redirect_stdout
import copy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_compact import Frozen, TOY, ROW
from training.reuse import accumulation as acc, train
from training.reuse.diagnostic import read_compact
from training.reuse.overlap import backward_turn, OverlapDraft, sample_positions
from training.reuse.recipe_runs import signatures
from training.reuse.supervision import selection


class TestAccumulation(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(500)

    def test_common_draws_and_learning_rate_at_each_endpoint(self):
        rows = selection(range(18618), acc.TURNS)
        self.assertEqual(train.digest(rows), acc.ORIGINAL)

        def stream(batch):
            for step in range(acc.TURNS // batch):
                for j in range(batch):
                    i = batch * step + j
                    yield rows[i], sample_positions(20 + i % 79, 64, 42, i, "matched")

        def draws(batch):
            import hashlib

            h = hashlib.sha256()
            for row in stream(batch):
                h.update(repr(row).encode())
            return h.digest()

        ref = draws(8)
        for batch, steps in [(64, 288), (512, 36)]:
            self.assertEqual(draws(batch), ref)
            self.assertEqual(acc.update_count(batch), steps)
            scale, points = acc.schedule(batch, train.MILESTONES)
            self.assertEqual(
                sorted(s * batch for s in points),
                [s * 8 for s in train.MILESTONES if (s * 8) % batch == 0],
            )
            lrs = [train.learning_rate((k + 1) * scale) for k in range(steps)]
            self.assertEqual(lrs.index(max(lrs)) + 1, 512 // batch)
            self.assertAlmostEqual(max(lrs), 4e-4)
            self.assertAlmostEqual(lrs[-1], 4e-5)
            self.assertIn(steps, points)

    def test_recipe_refuses_confounds(self):
        for batch, limit in ((64, 288), (512, 36)):
            opts = dict(
                mode="overlap",
                gpu="A6000",
                limit=limit,
                features="panel",
                anchors=64,
                sampler="matched",
                chunk=64,
                turns_per_update=batch,
            )
            train.validate_recipe(NS(**opts))
            for k, v in [
                ("sampler", "assistant"),
                ("capacity", {}),
                ("revisit", "cycle"),
                ("anchors", 512),
                ("features", None),
                ("chunk", 16),
                ("limit", 2304),
                ("gpu", "cpu"),
                ("turns_per_update", 128),
                ("turns_per_update", 8),
                ("mode", "prefix"),
            ]:
                with self.assertRaises(ValueError, msg=k):
                    train.validate_recipe(NS(**dict(opts, **{k: v})))

    def test_replay_separates_models_and_checks_exposure(self):
        base = signatures(2304)["overlap-matched-64-2304"]
        with (
            TemporaryDirectory() as root,
            patch("training.reuse.diagnostic.OverlapDraft", side_effect=lambda: OverlapDraft(TOY)),
        ):
            for batch in acc.BATCHES:
                sig = dict(base, **acc.signature(batch))
                n = sig["steps"]
                progress = dict(step=n, validated=n, rows=8105875, anchors=1167256)
                ck = Path(root) / "last.pt"
                state = dict(model=OverlapDraft(TOY).state_dict(), signature=sig, progress=progress)
                torch.save(state, ck)
                self.assertEqual(read_compact(ck)[0], f"overlap-matched-64-b{batch}-{n}")
                for k, v in [
                    ("steps", 2304),
                    ("batch", 8),
                    ("order", "another"),
                    ("selection", "other"),
                    ("seed", 43),
                    ("update_by", "index"),
                ]:
                    torch.save(dict(state, signature=dict(sig, **{k: v})), ck)
                    with self.assertRaises(ValueError, msg=k):
                        read_compact(ck)
                for k in ("rows", "anchors", "step", "validated"):
                    with self.assertRaises(ValueError, msg=k):
                        acc.check_counts(sig, dict(progress, **{k: progress[k] - 1}))

    def test_gradient_averages_whole_turns_before_clipping(self):
        target = Frozen()
        one = OverlapDraft(TOY)
        large = copy.deepcopy(one)
        rows = [dict(ROW, completion_ids=ROW["completion_ids"][: 1 + i % 4]) for i in range(64)]
        gradients = []
        for k in range(0, 64, 8):
            one.zero_grad(set_to_none=True)
            for row in rows[k : k + 8]:
                cuts = list(range(len(row["completion_ids"])))
                backward_turn(one, target, row, cuts, 8)
                backward_turn(large, target, row, cuts, 64)
            gradients.append(torch.cat([p.grad.flatten() for p in one.parameters()]))
        actual = torch.cat([p.grad.flatten() for p in large.parameters()])
        torch.testing.assert_close(actual, torch.stack(gradients).mean(0), atol=1e-6, rtol=1e-5)

    @patch.dict(os.environ, REUSE_COMMIT="a" * 40)
    def test_partial_update_restarts_from_last_boundary(self):
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([2, 1]))] * 2, torch.tensor([7]), torch.tensor([2, 6]))]
        rows = [dict(ROW, completion_ids=[2, i % 17, 4]) for i in range(128)]

        def run(folder):
            args = NS(
                gpu="cpu",
                mode="overlap",
                anchors=64,
                sampler="matched",
                chunk=64,
                limit=2,
                turns_per_update=64,
                features="panel",
                out=folder,
            )
            train.train(args, target, rows, [], dict(slurm="smoke"))

        seen = []

        def stop(*args, **kwargs):
            seen.append(args[2])
            if len(seen) == 69:
                train.request_stop()
            return backward_turn(*args, **kwargs)

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            patch.object(train, "OverlapDraft", side_effect=lambda: OverlapDraft(TOY)),
            patch.object(train, "selection_panel", return_value=panel),
            patch.object(train, "STOP", False),
            patch.object(train, "MILESTONES", (0, 8, 16)),
            patch.object(acc, "TURNS", 128),
            patch.object(acc, "verify"),
            patch("training.reuse.capacity.expected_counts", return_value=(384, 768)),
        ):
            a, b = Path(tmp) / "direct", Path(tmp) / "interrupted"
            a.mkdir()
            b.mkdir()
            run(a)
            with (
                patch.object(train, "backward_turn", side_effect=stop),
                self.assertRaises(SystemExit) as ex,
            ):
                run(b)
            self.assertEqual(ex.exception.code, 75)

            def read(d):
                return torch.load(d / "last.pt", weights_only=True)

            self.assertEqual(read(b)["progress"]["step"], 1)
            train.STOP = False
            run(b)
            direct, resumed = read(a), read(b)
            self.assertEqual(direct["progress"], resumed["progress"])
            for name in ("model", "optimizer"):
                torch.testing.assert_close(direct[name], resumed[name], atol=0, rtol=0)
            records = [
                json.loads(line) for f in b.glob("curve-*.jsonl") for line in f.read_text().splitlines()
            ]
            self.assertEqual(
                sorted((r["turns"], r["lr"]) for r in records if "train" in r),
                [(64, train.learning_rate(8)), (128, train.learning_rate(16))],
            )
