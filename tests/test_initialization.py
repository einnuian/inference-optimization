"""Keep the sampling stream fixed across paired changes to Compact's initial weights."""
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse.artifacts import digest, read
from training.reuse.compact import Compact, Config
from training.reuse.diagnostic import read_compact
from training.reuse.initialization import draw, EXPOSURE, SEEDS
from training.reuse.continuation import Continuation
from training.reuse.revisit import ORIGINAL
from training.reuse.selection import FEATURES
from training.reuse.train import DATA_SHA, TARGET, train, validate_recipe

try:
    from test_compact import TOY, Frozen, ROW
except ImportError:
    from .test_compact import TOY, Frozen, ROW


def options(**changes):
    return SimpleNamespace(**(dict(mode="prefix", gpu="cpu", sampler="matched", anchors=64,
                                   features="panel", chunk=64, init_seed=43, limit=256) | changes))


def tiny():
    return Compact(TOY)


class TestInitialization(unittest.TestCase):
    @patch("training.reuse.initialization.Compact", new=tiny)
    @patch("training.reuse.continuation.Continuation", new=lambda rule: Continuation(rule, TOY))
    def test_retrieval_pair_shares_exact_initial_tensors(self):
        for seed in SEEDS:
            original, _ = draw(seed)
            a, d = draw(seed, "adapter")
            b, e = draw(seed, "same-row")
            self.assertEqual(d, e)
            self.assertEqual(a.rule, "adapter")
            self.assertEqual(b.rule, "same-row")
            for k, v in original.state_dict().items():
                self.assertTrue(torch.equal(v, b.state_dict()[k]))
            for rule in ("same-row", "adapter"):
                validate_recipe(options(init_seed=seed, continuation=rule))
                with self.assertRaises(ValueError):
                    validate_recipe(options(init_seed=seed, continuation=rule, anchors=512))
                with self.assertRaises(ValueError):
                    validate_recipe(options(init_seed=seed, continuation=rule, gate="token"))

    @patch("training.reuse.continuation.Continuation", new=lambda rule: Continuation(rule, TOY))
    @patch.dict(os.environ, REUSE_COMMIT="d"*40)
    def test_training_and_replay_of_both_arms(self):
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([4, 3]))]*2, torch.tensor([5]), torch.tensor([6, 9]))]
        for variant in ("adapter", "same-row"):
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                    patch("training.reuse.train.selection_panel", return_value=panel), \
                    patch("training.reuse.train.MILESTONES", (0, 1)), \
                    patch("training.reuse.initialization.check_counts") as counts, \
                    patch("training.reuse.spacing.verify_exposure") as exposure:
                path = Path(tmp)
                train(options(out=path, limit=1, continuation=variant), target, [ROW]*8,
                      [], dict(slurm="test"))
                counts.assert_called_once()
                exposure.assert_called_once()
                meta = read(path/"trained.json")
                self.assertEqual(meta["signature"]["initial_sha256"], draw(43, variant)[1])
                self.assertEqual(meta["signature"]["continuation"], variant)
                self.assertEqual(meta["fixed_sha256"], sha_file(path/"fixed-0001.pt"))
                payload = torch.load(path/"fixed-0001.pt", weights_only=True)
                payload["signature"].update(limit=256, order=ORIGINAL, model=asdict(Config()))
                payload["best"]["step"] = 256
                checkpoint = path/"fixed-0256.pt"
                torch.save(payload, checkpoint)
                receipt = dict(signature=payload["signature"], progress=dict(validated=256),
                               fixed_sha256=sha_file(checkpoint))
                name, model, _ = read_compact(checkpoint, receipt=receipt)
                self.assertEqual(name, f"prefix-{variant}-64-init43-256")
                self.assertEqual(model.rule, variant)
                for change in [dict(continuation="aligned"), dict(anchors=512)]:
                    altered = payload["signature"] | change
                    torch.save(payload | dict(signature=altered), checkpoint)
                    with self.assertRaises(ValueError):
                        read_compact(checkpoint, receipt=receipt | dict(
                            signature=altered, fixed_sha256=sha_file(checkpoint)))

    @patch("training.reuse.continuation.Continuation", new=lambda rule: Continuation(rule, TOY))
    @patch.dict(os.environ, REUSE_COMMIT="d"*40)
    def test_dense_architecture_counts_and_fixed_checkpoint(self):
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([4, 3]))]*2, torch.tensor([5]), torch.tensor([6, 9]))]
        for rule in ("adapter", "same-row"):
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                    patch("training.reuse.train.selection_panel", return_value=panel), \
                    patch("training.reuse.train.MILESTONES", (0, 1)):
                path = Path(tmp)
                args = options(out=path, limit=1, continuation=rule, init_seed=None, anchors=512)
                with patch("training.reuse.initialization.check_counts") as counts:
                    train(args, target, [ROW]*8, [], dict(slurm="test"))
                    counts.assert_called_once()
                    self.assertEqual(counts.call_args.args[0], 512)
                payload = torch.load(path/"fixed-0001.pt", weights_only=True)
                payload["signature"].update(limit=256, order=ORIGINAL, model=asdict(Config()))
                payload["best"]["step"] = 256
                checkpoint = path/"fixed-0256.pt"
                torch.save(payload, checkpoint)
                progress = dict(step=256, validated=256, anchors=850568, rows=5923351, tokens=3235040)
                receipt = dict(signature=payload["signature"], progress=progress,
                               fixed_sha256=sha_file(checkpoint))
                name, model, _ = read_compact(checkpoint, receipt=receipt)
                self.assertEqual((name, model.rule), (f"prefix-{rule}-512-256", rule))
                for change in [dict(progress=progress | {"rows": 897637}),
                               dict(fixed_sha256="altered")]:
                    with self.assertRaises(ValueError):
                        read_compact(checkpoint, receipt=receipt | change)
                torch.save(payload | dict(progress=progress), checkpoint)
                with self.assertRaises(ValueError):
                    read_compact(checkpoint, receipt=receipt)

    def test_restrict_to_matched_pilots(self):
        for seed in SEEDS:
            for cap in EXPOSURE:
                validate_recipe(options(init_seed=seed, anchors=cap))
        for rule in ("same-row", "adapter"):
            args = dict(init_seed=None, continuation=rule, anchors=512)
            validate_recipe(options(**args))
            validate_recipe(options(**args, gpu="L40", limit=2304))
            for change in (dict(gpu="L40", limit=256), dict(continuation="aligned"),
                           dict(anchors=128), dict(gate="context"), dict(sampler="spread")):
                with self.assertRaises(ValueError):
                    validate_recipe(options(**(args | change)))
        for bad in (dict(init_seed=42), dict(anchors=128), dict(limit=2304), dict(gate="token"),
                    dict(continuation="aligned"), dict(mode="overlap"), dict(sampler="spread"),
                    dict(chunk=32), dict(gpu="L40"), dict(turns_per_update=512), dict(features=None),
                    dict(revisit="cycle"), dict(pause_after=4), dict(dspark_recipe=True)):
            with self.assertRaises(ValueError):
                validate_recipe(options(**bad))

    @patch("training.reuse.initialization.Compact", new=tiny)
    def test_restore_the_original_rng(self):
        before = torch.get_rng_state()
        hashes = [draw(seed)[1] for seed in (43, 44, 43)]
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertNotEqual(hashes[0], hashes[1])
        self.assertEqual(hashes[0], hashes[2])

    @patch("training.reuse.initialization.Compact", new=tiny)
    @patch.dict(os.environ, REUSE_COMMIT="d"*40)
    def test_training_seed_and_counts(self):
        from training.refresh_warmup import sample_cuts
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([4, 3]))]*2, torch.tensor([5]), torch.tensor([6, 9]))]
        for cap in EXPOSURE:
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                    patch("training.reuse.train.selection_panel", return_value=panel), \
                    patch("training.reuse.train.sample_cuts", wraps=sample_cuts) as cuts, \
                    patch("training.reuse.train.MILESTONES", (0, 1)), \
                    patch("training.reuse.initialization.check_counts") as check:
                path = Path(tmp)
                train(options(out=path, limit=1, anchors=cap), target, [ROW]*8, [], dict(slurm="test"))
                meta = read(path/"trained.json")
                check.assert_called_once()
                self.assertEqual(check.call_args.args[0], cap)
                self.assertEqual(digest(check.call_args.args[1]), digest(meta["progress"]))
                self.assertEqual([c.args[1:] for c in cuts.call_args_list], [(cap, 42, i) for i in range(8)])
                self.assertEqual(meta["signature"]["seed"], 42)
                self.assertEqual(meta["signature"]["init_seed"], 43)
                self.assertEqual(meta["signature"]["initial_sha256"], draw(43)[1])
                self.assertEqual(meta["fixed_sha256"], sha_file(path/"fixed-0001.pt"))

    @patch("training.reuse.initialization.Compact", new=tiny)
    def test_only_replay_the_fixed_weights(self):
        for cap, (starts, rows) in EXPOSURE.items():
            model, initial = draw(44)
            progress = dict(step=256, validated=256, anchors=starts, rows=rows, tokens=3235040)
            sig = dict(mode="prefix", seed=42, steps=2304, limit=256, batch=8, gpu="cpu",
                       sampler="matched", chunk=64, anchors=cap, data=DATA_SHA, teacher=TARGET,
                       order=ORIGINAL, selection=FEATURES, model=asdict(Config()), init_seed=44,
                       initial_sha256=initial)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"fixed.pt"
                def save(spec, step=256):
                    torch.save(dict(signature=spec, model=model.state_dict(), best=dict(step=step)), path)
                    return dict(signature=spec, progress=progress, fixed_sha256=sha_file(path))
                receipt = save(sig)
                name, _, _ = read_compact(path, receipt=receipt)
                self.assertEqual(name, f"prefix-matched-{cap}-init44-256")
                for bad in (dict(progress=progress|dict(rows=rows+1)), dict(fixed_sha256="invalid")):
                    with self.assertRaises(ValueError):
                        read_compact(path, receipt=receipt|bad)
                for bad in (dict(seed=44), dict(order="new"), dict(gate="context"),
                            dict(initial_sha256="wrong"), dict(init_seed=43), dict(anchors=128)):
                    with self.assertRaises(ValueError):
                        read_compact(path, receipt=save(sig|bad))
                with self.assertRaises(ValueError):
                    read_compact(path, receipt=save(sig, 128))
