"""Judge two additional models at the same update and on the same stored labels."""
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import read
from training.reuse.compact import Config
from training.reuse.diagnostic import read_compact
from training.reuse.gated import Gated, RULES
from training.reuse.revisit import ORIGINAL
from training.reuse.selection import FEATURES
from training.reuse.train import DATA_SHA, TARGET, train, validate_recipe

try:
    from test_compact import TOY, Frozen, ROW
except ImportError:
    from .test_compact import TOY, Frozen, ROW


def options(**changes):
    return NS(**(dict(mode="prefix", gpu="cpu", sampler="matched", anchors=64, features="panel",
                      chunk=64, gate="context", limit=256) | changes))


def small(rule):
    return Gated(rule, TOY)


class TestGateTraining(unittest.TestCase):
    def test_same_inputs(self):
        for gate in RULES:
            for gpu in ("cpu", "A6000", "L40", "L40S"):
                validate_recipe(options(gate=gate, gpu=gpu, limit=256 if gpu == "cpu" else 2304))
        for bad in [dict(continuation="aligned"), dict(gate="bad"), dict(features=None),
                    dict(anchors=512), dict(chunk=32), dict(revisit="cycle"), dict(mode="overlap"),
                    dict(gpu="H100", limit=2304), dict(sampler="spread"), dict(turns_per_update=64),
                    dict(sampler="assistant"), dict(dspark_recipe=True), dict(limit=32)]:
            with self.assertRaises(ValueError):
                validate_recipe(options(**bad))

    @patch.dict(os.environ, REUSE_COMMIT="b"*40)
    def test_train_persists_fixed_weights(self):
        torch.manual_seed(519)
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([4, 3]))]*2, torch.tensor([5]), torch.tensor([6, 9]))]
        for gate in RULES:
            with TemporaryDirectory() as tmp, patch("training.reuse.gated.Gated", side_effect=small), \
                    patch("training.reuse.train.selection_panel", return_value=panel), \
                    patch("training.reuse.train.MILESTONES", (0, 1)), \
                    patch("training.reuse.spacing.verify_exposure") as check, redirect_stdout(StringIO()):
                path = Path(tmp)
                args = options(out=path, gate=gate, limit=1)
                train(args, target, [ROW]*8, [], dict(slurm="fixture"))
                check.assert_called_once()
                receipt = read(path/"trained.json")
                self.assertEqual(receipt["progress"]["validated"], 1)
                self.assertEqual(receipt["progress"]["anchors"], 32)
                self.assertEqual(receipt["signature"]["gate"], gate)
                self.assertEqual(receipt["fixed_sha256"], sha_file(path/"fixed-0001.pt"))
                self.assertEqual(receipt["selected_sha256"], sha_file(path/"selected.pt"))

    def test_restore_only_fixed_verified_run(self):
        record = dict(step=256, validated=256, rows=897637, anchors=129260, tokens=3235040)
        for gate in RULES:
            sig = dict(mode="prefix", seed=42, steps=2304, limit=256, batch=8, gpu="cpu",
                       sampler="matched", chunk=64, anchors=64, gate=gate, data=DATA_SHA,
                       teacher=TARGET, order=ORIGINAL, selection=FEATURES, model=asdict(Config()))
            with TemporaryDirectory() as tmp, patch("training.reuse.gated.Gated", side_effect=small):
                path = Path(tmp)/"fixed-0256.pt"
                ck = dict(signature=sig, model=small(gate).state_dict(), best=dict(step=256))
                torch.save(ck, path)
                receipt = dict(signature=sig, progress=record, fixed_sha256=sha_file(path))
                write_json(path.parent/"trained.json", receipt)
                name, net, _ = read_compact(path)
                self.assertEqual((name, net.rule), (f"prefix-gate-{gate}-64-256", gate))
                for bad in [dict(progress=record|dict(anchors=127)), dict(fixed_sha256="stale"),
                            dict(signature=sig|dict(continuation="aligned"))]:
                    with self.assertRaises(ValueError):
                        read_compact(path, receipt=receipt|bad)
