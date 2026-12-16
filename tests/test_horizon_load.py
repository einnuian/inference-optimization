"""Reject stale checkpoints, different training exposures and accidental CPU claims."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_compact import Frozen, TOY
from training.candidate_retention import write_json
from training.reuse.artifacts import read
from training.reuse.compact import Compact
from training.reuse.horizon_fit import fit
from training.reuse.horizon_load import TRAINING, restore_pair


class PairedCheckpoint(unittest.TestCase):
    @patch.dict(os.environ, REUSE_COMMIT=TRAINING, SLURM_JOB_ID="123")
    def test_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(903)
            base, teacher = Compact(TOY), Frozen().bfloat16()
            rows = [dict(prompt_ids=[1, 3], completion_ids=list(range(10))) for _ in range(2048)]
            folder = Path(tmp)
            args = SimpleNamespace(parent="matched-4608", gpu="cpu", root=None, features=None, out=folder)
            m = "training.reuse.horizon_fit."
            panel = [([torch.randn(4, TOY.target).bfloat16() for _ in TOY.taps],
                      torch.tensor([5]), torch.tensor([3, 2]))]
            with patch("builtins.print"), patch(m+"original", return_value=(base, "fixed")), \
                    patch(m+"selection_panel", return_value=panel), patch(m+"snapshot"), \
                    patch(m+"target_model", return_value=teacher):
                fit(args, rows, None)
            def load(pilot=True):
                return restore_pair(folder, args.parent, base, "fixed", rows, pilot=pilot)
            with patch.dict(os.environ, REUSE_COMMIT="new-readout"):
                models, receipt = load()
            self.assertEqual(receipt["steps"], 1)
            self.assertTrue(torch.equal(models["cropped"].positions, models["fifteen"].positions[:7]))
            with self.assertRaises(ValueError):
                load(False)
            dest = folder/"complete.json"
            good = read(dest)
            for field in ("release", "device", "source", "weights", "order"):
                bad = read(dest)
                bad["signature"][field] = "changed"
                write_json(dest, bad)
                with self.assertRaises(ValueError):
                    load()
                write_json(dest, good)
            bad = read(dest)
            bad["records"][0]["exposure"]["tokens"] += 5
            write_json(dest, bad)
            with self.assertRaises(ValueError):
                load()
            write_json(dest, good)
            with (folder/"width-15.pt").open("ab") as f:
                f.write(b"more")
            with self.assertRaises(ValueError):
                load()
