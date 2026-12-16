"""Exercise both fixed exposure points, including a resume before validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from training.reuse import update_records as u
from training.reuse.diagnostic import read_compact
from training.reuse.matched_round1 import COUNTS
from training.reuse.train import learning_rate


def save(path, data):
    path.write_text(json.dumps(data))


class Records(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        d = self.d = Path(t.name)/"888"
        d.mkdir()
        counts = [[COUNTS[0]//72, 24001, 24000, COUNTS[1]//72] for _ in range(72)]
        counts[-1][0] += COUNTS[0] % 72
        counts[-1][3] += COUNTS[1] % 72
        audit = {"synthetic": True}
        self.enterContext(patch.multiple(u, COUNTS_SHA=u.digest(counts), AUDIT_SHA=u.digest(audit)))
        self.enterContext(patch.object(u, "Compact", lambda: torch.nn.Linear(2, 2)))
        spec = self.spec = u.signature("A6000", audit)
        runtime = dict(gpu=u.GPUS["A6000"], target=u.TARGET, torch=u.TORCH, release=u.TRAINER, slurm="888")
        progress = dict(step=0, validated=-1, tokens=0, rows=0, best=None)
        self.rows, self.files, fixed = [], [], {}
        for j, group in enumerate(counts, 1):
            if j in (1, 37, 49):
                name = "888-"+str(j)
                save(d/f"run-{name}.json", dict(runtime=runtime, signature=spec, initial_progress=progress))
                self.files.append(d/f"curve-{name}.jsonl")
                self.rows.append([])
            if j in (37, 72):
                at = 36 if j == 37 else 72
                metrics = dict(first=[100-at, 128], second=[20, 128], supervised=889, loss=2., kl=1., weight=400.)
                val = dict(step=at, validation=metrics)
                best = u.validation(val)
                path = d/f"fixed-{at:04d}.pt"
                torch.save(dict(signature=spec, best=best, model=u.Compact().state_dict()), path)
                fixed[str(at)] = u.sha_file(path)
                progress.update(validated=at, best=progress["best"] or best)
                if at == 36:
                    self.rows[-1].append(val)
            n, one, two, total = group
            train = dict(first=[1, one], second=[1, two], supervised=total, loss=3., kl=4., weight=500.)
            record = dict(step=j, train=train, tokens=n, turns=j*512, norm=5., seconds=20.,
                          lr=learning_rate(j*64, 4608))
            self.rows[-1].append(record)
            progress.update(step=j, rows=progress["rows"]+total, tokens=progress["tokens"]+n)
        self.rows[-1].append(val)
        self.write()
        self.receipt = dict(signature=spec, epoch_files=fixed, progress=progress)
        save(d/"trained.json", self.receipt)

    def write(self):
        for f, data in zip(self.files, self.rows, strict=True):
            f.write_text("".join(json.dumps(r)+"\n" for r in data))

    def test_two_checkpoints(self):
        for step in (36, 72):
            name, model, sha = read_compact(self.d/f"fixed-{step:04d}.pt")
            self.assertEqual(name, f"prefix-control512-{step}")
            self.assertEqual(sha, self.receipt["epoch_files"][str(step)])
            self.assertFalse(model.training)
            self.assertTrue(all(p.dtype == torch.bfloat16 and not p.requires_grad for p in model.parameters()))

    def test_changed_signature(self):
        for field, value in (("batch", 8), ("order", "changed"), ("mode", "overlap"), ("limit", 36),
                             ("batches", "wrong"), ("gpu", "H100"), ("extra", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                u.history(self.d, self.receipt | {"signature": self.spec | {field: value}})

    def test_reassigned_tokens_and_missing_validation(self):
        self.rows[0][1]["tokens"] += 1
        self.rows[0][2]["tokens"] -= 1
        self.write()
        with self.assertRaises(ValueError):
            read_compact(self.d/"fixed-0036.pt")
        self.rows[0][1]["tokens"] -= 1
        self.rows[0][2]["tokens"] += 1
        self.rows[1].pop(0)
        self.write()
        with self.assertRaises(ValueError):
            read_compact(self.d/"fixed-0072.pt")

    def test_invalid_resume(self):
        f = self.d/"run-888-49.json"
        run = u.read(f)
        run["initial_progress"]["validated"] = -1
        save(f, run)
        with self.assertRaises(ValueError):
            read_compact(self.d/"fixed-0036.pt")

    def test_wrong_file_or_weight(self):
        path = self.d/"fixed-0072.pt"
        alias = self.d/"selected.pt"
        alias.write_bytes(path.read_bytes())
        with self.assertRaises(ValueError):
            read_compact(alias)
        weight = torch.load(path, weights_only=True)
        weight["model"]["weight"][0, 0] += 1
        torch.save(weight, path)
        with self.assertRaises(ValueError):
            read_compact(path)

    def test_wrong_score(self):
        self.rows[-1][-1]["validation"]["first"][0] -= 1
        self.write()
        with self.assertRaises(ValueError):
            read_compact(self.d/"fixed-0072.pt")
