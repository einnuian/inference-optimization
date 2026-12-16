"""Check one-step readiness, paired checkpoint recovery and audit rejection."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_compact import TOY, Frozen
from training.reuse.artifacts import read
from training.reuse.compact import Compact
from training.reuse.horizon_fit import check_curve, checkpoint, fit, resume, signature
from training.reuse.horizon_steps import minibatch, order, pair, update


class Fit(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        torch.manual_seed(16)
        self.folder = Path(self.tmp.name)
        self.base, self.teacher = Compact(TOY), Frozen()
        self.rows = [dict(prompt_ids=[1, 3], completion_ids=list(range(10))) for _ in range(2048)]
        self.idx = order(self.rows)
        self.args = SimpleNamespace(parent="matched-4608", gpu="cpu", root=None,
                                    features=None, out=self.folder)

    @patch.dict(os.environ, REUSE_COMMIT="fixed", SLURM_JOB_ID="001")
    def test_end_to_end_one_update(self):
        m = "training.reuse.horizon_fit."
        panel = [([torch.randn(4, TOY.target).bfloat16() for _ in TOY.taps],
                  torch.tensor([5]), torch.tensor([3, 2]))]
        with patch("builtins.print"), patch(m+"original", return_value=(self.base, "weights")), \
                patch(m+"selection_panel", return_value=panel), patch(m+"snapshot"), \
                patch(m+"target_model", return_value=self.teacher.bfloat16()):
            fit(self.args, self.rows, None)
            with self.assertRaises(FileExistsError):
                fit(self.args, self.rows, None)
        receipt = read(self.folder/"complete.json")
        self.assertEqual(set(receipt["final"]), {"seven", "fifteen", "cropped"})
        self.assertEqual(set(receipt["checkpoints"]), {"width-7.pt", "width-15.pt"})
        self.assertGreater(receipt["records"][0]["metrics"]["15"]["new_weight"], 0)
        for key in ("norm", "new_weight", "supervised", "fractions", "position_norms"):
            bad = deepcopy(receipt["records"])
            bad[0]["metrics"]["15"][key] = [] if key in ("fractions", "position_norms") else float("inf")
            with self.assertRaises(ValueError):
                check_curve(bad, receipt["signature"], self.rows, self.idx, complete=True)

    @patch.dict(os.environ, REUSE_COMMIT="fixed")
    def test_resume_both_models_and_reject_changed_order(self):
        self.args.gpu = "L40S"
        spec = signature(self.args, "weights", self.idx)
        models, opts = pair(self.base, "cpu")
        curve = []
        for i in range(1, 33):
            batch, exposure = minibatch(self.rows, self.idx, i, 64, [7, 15])
            curve.append(update(models, opts, self.teacher, batch, exposure, i))
        path = self.folder/"last.pt"
        checkpoint(path, spec, curve, models, opts)
        copies, optimizers = pair(self.base, "cpu")
        with self.assertRaises(ValueError):
            resume(path, spec, self.rows, self.idx[::-1], copies, optimizers)
        got = resume(path, spec, self.rows, self.idx, copies, optimizers)
        self.assertEqual(got, curve)
        self.assertEqual(spec["steps"], 256)
        batch, exposure = minibatch(self.rows, self.idx, 33, 64, [7, 15])
        a = update(models, opts, self.teacher, batch, exposure, 33)
        b = update(copies, optimizers, self.teacher, batch, exposure, 33)
        self.assertEqual(a, b)
        for original, copy in zip(models, copies, strict=True):
            for x, y in zip(original.parameters(), copy.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
