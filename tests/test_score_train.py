"""Match the original history read and preserve every optimizer across restarts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import Frozen, ROW, TOY
from training.refresh_warmup import sample_cuts
from training.reuse import score_train as s, shortlist_train as shared
from training.reuse.artifacts import read
from training.reuse.continuation import Continuation
from training.reuse.supervision import distill


class Train(TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.teach = Frozen()
        self.models, self.optim = s.students(TOY)
        self.rows = [dict(ROW, completion_ids=[j%17 for j in range(n)]) for n in range(60, 76)]
        self.order = list(range(16))
        self.progress = s.start()

    def step(self, stop=lambda: False):
        return s.update(self.models, self.optim, self.teach, self.rows, self.order, self.progress, stop)

    def hashes(self):
        return [s.fingerprint(m) for m in self.models.values()]

    def test_single_original_update_and_no_frozen_gradients(self):
        model = Continuation("same-row", TOY)
        model.load_state_dict(self.models["original"].state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=s.train.learning_rate(1),
                                betas=(.9, .95), weight_decay=.01, fused=False)
        self.assertEqual(len(set(self.hashes())), 1)
        with patch.object(self.teach, "model", wraps=self.teach.model) as call:
            result = self.step()
        self.assertEqual(call.call_count, 8)
        self.assertEqual(result["counts"]["anchors"], sum(min(n, 64) for n in range(60, 68)))
        for i in range(8):
            row = self.rows[i]
            cuts = sample_cuts(len(row["completion_ids"]), 64, 42, i)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                value, _ = distill(model, self.teach, row, cuts, "prefix")
            (value/8).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        self.assertEqual(self.hashes()[0], s.fingerprint(model))
        self.assertEqual(self.hashes()[0], self.hashes()[1])
        self.assertNotEqual(self.hashes()[1], self.hashes()[2])
        self.step()
        # The history gate starts at zero. The gradient on the gain differs
        # before Adam's updates necessarily round to distinct FP32 values.
        a, b = (self.models[k].final.weight for k in ("original", "separate"))
        self.assertFalse(torch.equal(a.grad, b.grad))
        self.assertFalse(torch.equal(self.optim["original"].state[a]["exp_avg"],
                                     self.optim["separate"].state[b]["exp_avg"]))
        self.assertTrue(all(p.grad is None for p in self.teach.parameters()))

    def test_nonzero_gate_exposes_the_gain_treatment(self):
        with torch.no_grad():
            for model in self.models.values():
                model.gate.weight.fill_(.2)
                model.final.weight.fill_(1.3)
        self.assertEqual(len(set(self.hashes())), 1)
        self.step()
        self.assertEqual(len(set(self.hashes())), 3)

    def test_recover_from_interrupt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"last.pt"
            spec = {"arms": list(s.ARMS)}
            seq = iter([False]*7+[True])
            self.assertIsNone(self.step(lambda: next(seq)))
            self.assertEqual(self.progress, s.start())
            self.step()
            shared.save(path, self.models, self.optim, spec, self.progress)
            self.step()
            expected, hashes = deepcopy(self.progress), self.hashes()
            self.models, self.optim = s.students(TOY)
            with self.assertRaises(ValueError):
                s.restore(path, self.models, self.optim, {"arms": ["other"]})
            self.progress = s.restore(path, self.models, self.optim, spec)
            self.step()
            self.assertEqual(expected, self.progress)
            self.assertEqual(hashes, self.hashes())

    def test_reject_incomplete_and_nonpaired_curves(self):
        m = dict(windows=128, possible=887, matched=0)
        curve = {str(step): {k: dict(m) for k in s.ARMS} for step in s.MILESTONES}
        p = dict(step=256, validated=256, tokens=3235040, anchors=129260, rows=897637, curve=curve)
        s.check(p)
        with self.assertRaises(ValueError):
            s.check(dict(p, anchors=129261))
        curve["0"]["scores"]["matched"] = 1
        with self.assertRaises(ValueError):
            s.check(p)
        del curve["0"]["scores"]
        with self.assertRaises(ValueError):
            s.check(p)

    def test_shared_training_driver(self):
        features = [torch.randn(4, TOY.target).bfloat16() for _ in range(3)]
        panel = [(features, torch.tensor([2]), torch.tensor([2, 3]))]
        spec = {"arms": list(s.ARMS)}
        got = []
        with (TemporaryDirectory() as tmp, patch.object(shared, "LIMIT", 1),
              patch.object(shared, "MILESTONES", (0, 1))):
            folder = Path(tmp)
            shared.fit(folder, self.teach.bfloat16(), self.rows, panel, dict(slurm="test"),
                       self.order, spec, self.models, self.optim, resume=s.restore, advance=s.update,
                       finish=lambda f, m, a, p: got.append(p))
            self.assertEqual(set(got[0]["curve"]), {"0", "1"})
            self.assertEqual(read(next(folder.glob("run-*.json")))["initial_progress"], s.start())
