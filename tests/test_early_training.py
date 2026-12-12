"""The three early CPU comparisons share optimizer steps, seeds and a validation panel."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import os
import unittest

import torch

from training.reuse.artifacts import read
from training.reuse.compact import Compact
from training.reuse.overlap import OverlapDraft
from training.reuse.train import train, validate_recipe

try:
    from test_compact import Frozen, TOY, ROW
except ImportError:
    from .test_compact import Frozen, TOY, ROW


class TestEarlyTraining(unittest.TestCase):
    def params(self, **change):
        return NS(**dict(dict(gpu="cpu", mode="overlap", anchors=64, sampler="matched",
                             chunk=64, limit=256, features="panel"), **change))

    def test_cpu_controls_do_not_change_production_rules(self):
        for opts in ({}, dict(mode="prefix"), dict(anchors=512),
                     dict(gpu="L40S", limit=2304), dict(gpu="A6000", mode="prefix", features=None)):
            validate_recipe(self.params(**opts))
        for opts in (dict(mode="uniform"), dict(mode="prefix", anchors=512),
                     dict(limit=2304), dict(features=None), dict(gpu="A6000")):
            with self.assertRaises(ValueError):
                validate_recipe(self.params(**opts))

    @patch.dict(os.environ, REUSE_COMMIT="a"*40)
    def test_bfloat16_update_and_validation_on_cpu(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        target = Frozen().bfloat16()
        panel = [([target.emb(torch.tensor([4, 3]))]*2, torch.tensor([5]), torch.tensor([6,9]))]
        for mode in ("overlap", "prefix"):
            with TemporaryDirectory() as tmp, \
                    patch("training.reuse.train.Compact", side_effect=lambda: Compact(TOY)), \
                    patch("training.reuse.train.OverlapDraft", side_effect=lambda: OverlapDraft(TOY)), \
                    patch("training.reuse.train.selection_panel", return_value=panel), \
                    patch("training.reuse.train.MILESTONES", (0, 1)):
                args = self.params(mode=mode, out=Path(tmp), limit=1)
                train(args, target, [ROW]*8, [], dict(slurm="fixture"))
                meta = read(args.out/"trained.json")
                self.assertEqual(meta["progress"]["validated"], 1)
                self.assertEqual(meta["progress"]["best"]["metrics"]["windows"], 1)
                self.assertEqual(meta["signature"]["gpu"], "cpu")
                self.assertTrue((args.out/"last.pt").is_file())
                self.assertTrue((args.out/"selected.pt").is_file())
