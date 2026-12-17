"""Confirm the compact transfer keeps the reference sampling, order and schedule separate."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_compact import TOY, Frozen, ROW
from training.reuse import dspark_updates as recipe, train
from training.reuse.diagnostic import read_compact
from training.reuse.overlap import OverlapDraft
from training.reuse.recipe_runs import signatures


def options(**changes):
    return NS(
        **dict(
            dict(
                dspark_recipe=True,
                gpu="L40",
                mode="overlap",
                anchors=512,
                sampler="assistant",
                turns_per_update=512,
                features="panel",
                chunk=64,
                limit=360,
                pause_after=None,
            ),
            **changes,
        )
    )


class Updates(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_schedules_cannot_be_mixed(self):
        for point in (4, 36, 72, None):
            train.validate_recipe(options(pause_after=point))
        for k, v in [
            ("limit", 36),
            ("chunk", 32),
            ("capacity", {}),
            ("revisit", "fixed"),
            ("turns_per_update", 8),
            ("mode", "prefix"),
            ("features", None),
            ("sampler", "matched"),
            ("anchors", 64),
            ("gpu", "cpu"),
            ("pause_after", 7),
        ]:
            with self.assertRaises(ValueError, msg=k):
                train.validate_recipe(options(**{k: v}))
        with self.assertRaises(ValueError):
            train.validate_recipe(options(dspark_recipe=False, pause_after=4))

    def test_exact_order_of_native_local_training(self):
        rows = recipe.order()
        self.assertEqual(len(rows), 184320)
        for epoch in range(10):
            already = epoch * 18432
            sample = rows[already : already + 18432]
            self.assertEqual(len(set(sample)), 18432)
            gen = torch.Generator().manual_seed(42 + epoch)
            self.assertEqual(sample, torch.randperm(18618, generator=gen).tolist()[:18432])

    def test_preceding_tokens_to_cuts_and_seed_after_dropped_tail(self):
        seeds = []

        def sampler(**kw):
            seeds.append(torch.initial_seed())
            self.assertEqual(kw["num_anchors"], 512)
            return torch.tensor([[2, 3, 4, 0]]), torch.tensor([[True, True, True, False]])

        row = dict(ROW, assistant_loss_mask=[0, 0, 1, 1, 1, 1])
        for cursor in (0, 18431, 18432, 184319):
            self.assertEqual(recipe.sample(sampler, row, cursor, "cpu"), [1, 2, 3])
        self.assertEqual(seeds, [42, 42 + 18431, 42 + 18618, 42 + 9 * 18618 + 18431])
        for i in (-1, 184320):
            with self.assertRaises(ValueError):
                recipe.sample(sampler, row, i, "cpu")
        with self.assertRaises(ValueError):
            recipe.sample(sampler, dict(row, completion_ids=[1]), 0, "cpu")
        with self.assertRaises(ValueError):
            recipe.sample(sampler, dict(row, prompt_ids=[0, 1, 2]), 0, "cpu")

    def test_replay_identifies_the_recipe_and_refuses_drift(self):
        sig = dict(signatures(2304)["overlap-matched-512-2304"], **recipe.signature())
        with (
            TemporaryDirectory() as root,
            patch("training.reuse.diagnostic.OverlapDraft", side_effect=lambda: OverlapDraft(TOY)),
        ):
            ck = Path(root) / "fixed-0004.pt"
            status = dict(
                signature=sig, model=OverlapDraft(TOY).bfloat16().state_dict(), best=dict(step=4)
            )
            torch.save(status, ck)
            self.assertEqual(read_compact(ck)[0], "overlap-assistant-512-deepspec-4")
            for change in (
                dict(order="changed"),
                dict(transfer=dict(sig["transfer"], passes=2)),
                dict(batch=8),
                dict(limit=4),
                dict(mode="detached"),
                dict(capacity={}),
            ):
                with self.assertRaises(ValueError):
                    recipe.verify(dict(sig, **change), 4)
            with self.assertRaises(ValueError):
                recipe.verify(sig, 7)
            with self.assertRaises(ValueError):
                recipe.optimizer(None, OverlapDraft(TOY))

    @patch.dict(os.environ, REUSE_COMMIT="a" * 40)
    def test_pausing_returns_a_fixed_checkpoint_and_resumes_without_reinitializing_the_schedule(self):
        # Replace the upstream implementation in this portable fixture. The external preflight uses DeepSpec.
        class Optimizer(torch.optim.AdamW):
            def __init__(self, model, **kw):
                assert kw["total_steps"] == 3 and kw["warmup_ratio"] == 0.04 and kw["weight_decay"] == 0.0
                super().__init__(model.parameters(), lr=kw["lr"])

            def get_learning_rate(self):
                return 0.0006

        def sampler(**kw):
            return torch.tensor([[2, 3, 4]]), torch.tensor([[True] * 3])

        net = Frozen().bfloat16()
        panel = [([net.emb(torch.tensor([2, 1]))] * 2, torch.tensor([7]), torch.tensor([2, 6]))]
        rows = [dict(ROW, assistant_loss_mask=[0, 0, 1, 1, 1, 1]) for i in range(9)]

        def run(folder, pause=None):
            args = options(
                gpu="cpu", out=folder, root=folder, limit=3, turns_per_update=3, pause_after=pause
            )
            train.train(args, net, rows, [], dict(slurm="test"))

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            patch.object(train, "OverlapDraft", side_effect=lambda: OverlapDraft(TOY)),
            patch.object(train, "selection_panel", return_value=panel),
            patch.object(train, "STOP", False),
            patch("training.reuse.artifacts.source", return_value=tmp),
            patch.object(recipe, "components", return_value=(sampler, Optimizer)),
            patch.multiple(
                recipe, TURNS=9, BATCH=3, PER_PASS=3, STEPS=3, EPOCHS=1, MILESTONES=(0, 1, 3), KEEP=(1,)
            ),
        ):
            direct, resumed = Path(tmp) / "direct", Path(tmp) / "resumed"
            direct.mkdir()
            resumed.mkdir()
            run(direct)
            with self.assertRaises(SystemExit) as stopped:
                run(resumed, 1)
            self.assertEqual(stopped.exception.code, 0)
            self.assertFalse((resumed / "trained.json").exists())
            self.assertTrue((resumed / "fixed-0001.pt").is_file())
            run(resumed)
            a, b = [torch.load(d / "last.pt", weights_only=True) for d in (direct, resumed)]
            self.assertEqual(a["progress"]["step"], 3)
            self.assertEqual(a["progress"]["anchors"], 27)
            self.assertEqual(a["progress"], b["progress"])
            for k in ("model", "optimizer"):
                torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
