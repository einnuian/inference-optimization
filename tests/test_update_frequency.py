"""Compare update frequency while preserving the exact training exposure."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from training.reuse import matched_round1 as match
from training.reuse.train import learning_rate, validate_recipe


def inputs(big=True, **extra):
    args = dict(match_round1=True, gpu="H100-PCIe", mode="prefix", matched_accumulation=big,
                update_inputs="pinned" if big else None,
                limit=72 if big else 4608, turns_per_update=512 if big else 8,
                anchors=64, sampler="matched", chunk=64, dspark_recipe=False)
    return SimpleNamespace(**(args | extra))


def register(a, scale):
    audit = dict(order_sha256="a", tokens=57_695_503, turns=36_864)
    sig = dict(limit=a.limit, order="a")
    return match.register(a, sig, audit, scale), sig


class Frequency(TestCase):
    def test_two_full_updates_and_fixed_checkpoints(self):
        from contextlib import nullcontext, redirect_stdout
        from io import StringIO
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from training.reuse import train

        class Tiny(torch.nn.Linear):
            def __init__(self):
                super().__init__(1, 1)

            def to(self, device):
                return self

        seen = []
        def distill(model, target, row, cuts, mode):
            seen.append((row["id"], cuts))
            return model.weight.square().sum(), torch.ones(8)
        ids = list(range(512))+list(range(511, -1, -1))
        rows = [dict(id=i, prompt_ids=[10], completion_ids=[1, 2]) for i in range(512)]
        audit = dict(order_sha256=train.digest(ids), turns=1024, tokens=3072)
        validation = [dict(loss=1., first=[n, 128], second=[1, 128], kl=.5) for n in (21, 20)]
        make = torch.optim.AdamW
        with TemporaryDirectory() as name, redirect_stdout(StringIO()), patch.dict(os.environ, {"REUSE_COMMIT": "test"}):
            d = Path(name)
            a = inputs(limit=2, root=d, out=d)
            with (patch.multiple(match, REFERENCE_STEPS=2, CONTROL_ENDS=(1, 2),
                                 TURNS=1024, COUNTS=(3072, 1024)),
                  patch.object(match, "verify", return_value=(ids, audit)),
                  patch("training.reuse.update_inputs.control", return_value=("inputs", [[1536, 512, 512, 512]]*2)),
                  patch.object(train, "Compact", Tiny), patch.object(train, "validate", side_effect=validation),
                  patch.object(train, "distill", side_effect=distill), patch.object(torch.cuda, "synchronize"),
                  patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                  patch.object(torch, "autocast", return_value=nullcontext()),
                  patch.object(torch.optim, "AdamW", side_effect=lambda p, **kw: make(p, lr=kw["lr"]))):
                train.train(a, None, rows, [], {"slurm": "test"})
            self.assertEqual(seen, [(i, train.sample_cuts(2, 64, 42, j)) for j, i in enumerate(ids)])
            result = train.read(d/"trained.json")
            self.assertEqual(result["signature"]["batch"], 512)
            self.assertEqual(result["progress"]["best"]["step"], 1)
            self.assertEqual(result["progress"]["validated"], 2)
            self.assertEqual(result["epoch_files"],
                             {str(i): train.sha_file(d/f"fixed-{i:04d}.pt") for i in (1, 2)})

    def test_matched(self):
        for gpu in match.CONTROL_GPUS:
            a = inputs(gpu=gpu)
            validate_recipe(a)
            ends, sig = register(a, 64)
            self.assertEqual(ends, (36, 72))
            self.assertEqual(sig["update_by"], "end_turn_8")
            self.assertEqual(sig["batch"], 512)
            self.assertEqual(sig["steps"], 72)
        ends, sig = register(inputs(False), 1)
        self.assertEqual(ends, (2304, 4608))
        self.assertNotIn("update_by", sig)
        for extra in (dict(limit=4608), dict(mode="overlap"), dict(gpu="cpu"), dict(features="test"),
                      dict(update_inputs=None),
                      dict(match_round1=False), dict(dspark_recipe=True), dict(anchors=512),
                      dict(turns_per_update=8), dict(sampler="assistant"), dict(gate="token")):
            with self.assertRaises(ValueError):
                validate_recipe(inputs(**extra))
        with self.assertRaises(ValueError):
            register(inputs(), 1)

    def test_schedule(self):
        ratio, _ = match.accumulation.schedule(512, set(match.EPOCH_ENDS))
        self.assertEqual(ratio, 64)
        rates = [learning_rate(i, 4608) for i in range(1, 4609)]
        compact = [learning_rate((j+1)*ratio, match.STEPS) for j in range(72)]
        self.assertEqual(compact, rates[63::64])
        self.assertEqual((compact[0], compact[-1]), (4e-4, 4e-5))
        self.assertEqual([i*512 for i in match.CONTROL_ENDS], [i*8 for i in match.EPOCH_ENDS])

    def test_count(self):
        for big in (True, False):
            a = inputs(big)
            _, sig = register(a, 64 if big else 1)
            p = dict(tokens=57_695_503, rows=16_211_186, step=a.limit, validated=a.limit)
            match.check_counts(p, sig)
            for k in (p if big else ("tokens", "step")):
                with self.assertRaises(ValueError):
                    match.check_counts(p | {k: p[k]-1}, sig)

    def test_average_then_clip(self):
        # One optimizer step uses the mean gradient over 512 replies.
        p = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        x = torch.linspace(0, 8, 512, dtype=p.dtype)
        for v in x:
            ((p*v).square()/512).backward()
        self.assertTrue(torch.allclose(p.grad, 2*x.square().mean()))
        norm = torch.nn.utils.clip_grad_norm_([p], 1.)
        self.assertGreater(float(norm), 1.)
        self.assertAlmostEqual(float(p.grad), 1., places=6)
