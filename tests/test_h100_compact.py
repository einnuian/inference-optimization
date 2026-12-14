"""Exercise the two-pass Compact checkpoint path with a small CPU model."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.reuse import matched_round1 as match, train


class CheckpointTests(unittest.TestCase):
    def test_decay(self):
        self.assertAlmostEqual(train.learning_rate(64, match.STEPS), .0004)
        self.assertGreater(train.learning_rate(2304, match.STEPS), .00004)
        self.assertAlmostEqual(train.learning_rate(4608, match.STEPS), .00004)

    def test_two_passes_and_selection(self):
        class Net(torch.nn.Linear):
            def __init__(self):
                super().__init__(1, 1)

            def to(self, device):
                return self

        seen = []

        def compute(model, target, row, cuts, mode):
            seen.append(row["id"])
            return model.weight.square().sum(), torch.ones(8)

        checks = [dict(loss=1., first=[n, 128], second=[2, 128], kl=1.) for n in (10, 9)]
        order = list(range(8)) + list(reversed(range(8)))
        rows = [dict(id=i, prompt_ids=[1], completion_ids=[2, 3]) for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"REUSE_COMMIT": "test"}):
            folder = Path(tmp)
            args = SimpleNamespace(root=folder, out=folder, gpu="H100-PCIe", match_round1=True,
                                   mode="prefix", limit=2, turns_per_update=8, anchors=64,
                                   sampler="matched", chunk=64, dspark_recipe=False)
            adam = torch.optim.AdamW
            with patch.object(match, "STEPS", 2), patch.object(match, "EPOCH_ENDS", (1, 2)), \
                    patch.object(match, "verify", return_value=(order, {"tokens": 48})), \
                    patch.object(train, "Compact", Net), patch.object(train, "validate", side_effect=checks), \
                    patch.object(train, "distill", side_effect=compute), patch.object(torch.cuda, "synchronize"), \
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
                    patch.object(torch, "autocast", return_value=nullcontext()), \
                    patch.object(torch.optim, "AdamW", side_effect=lambda p, **kw: adam(p, lr=kw["lr"])):
                train.validate_recipe(args)
                train.train(args, None, rows, [], {"slurm": "test"})
            self.assertEqual(seen, order)
            result = json.loads((folder / "trained.json").read_text())
            self.assertEqual(result["progress"]["best"]["step"], 1)
            self.assertEqual(result["progress"]["step"], 2)
            self.assertEqual(result["signature"]["steps"], 2)
            for step in (1, 2):
                ckpt = torch.load(folder / f"fixed-{step:04d}.pt", weights_only=True)
                self.assertEqual(ckpt["best"]["step"], step)
