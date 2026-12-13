"""Resume all students at an identical batch boundary and check recorded exposure."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from test_compact import Frozen, ROW, TOY
from training.reuse.compact import Compact
from training.reuse.shortlist_train import (
    MILESTONES, RULES, check_final, count, fingerprint, initialize, read_reply, restore,
    save, signature, start, update)
from training.reuse.supervision import distill, selection
from training.refresh_warmup import sample_cuts


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.original, self.target = Compact(TOY), Frozen()
        self.models, self.options = initialize(self.original)
        self.rows = [dict(ROW, completion_ids=[j%17 for j in range(68+i)]) for i in range(16)]
        self.order = list(range(16))
        self.p = start()

    def step(self, stopped=lambda: False):
        return update(self.models, self.options, self.target, self.rows, self.order, self.p, stopped)

    def test_synchronized_steps(self):
        self.assertEqual({fingerprint(m) for m in self.models.values()}, {fingerprint(self.original)})
        with patch.object(self.target, "model", wraps=self.target.model) as forward:
            record = self.step()
        self.assertEqual(forward.call_count, 8)
        self.assertEqual(record["counts"]["anchors"], 8*64)
        self.assertEqual(self.p["step"], 1)
        self.assertEqual(len({fingerprint(m) for m in self.models.values()}), 3)
        self.assertEqual(self.p["auxiliary_rows"], self.p["auxiliary_anchors"]*7)
        self.assertTrue(all(t.grad is None for t in self.target.parameters()))
        baseline, opt = initialize(self.original)
        for i, row in enumerate(self.rows[:8]):
            cuts = sample_cuts(len(row["completion_ids"]), 64, 42, i)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                value, _ = distill(baseline["original"], self.target, row, cuts, "prefix")
            (value / 8).backward()
        torch.nn.utils.clip_grad_norm_(baseline["original"].parameters(), 1., error_if_nonfinite=True)
        opt["original"].step()
        self.assertEqual(fingerprint(self.models["original"]), fingerprint(baseline["original"]))

    def test_resume_restores_adam_and_exposure(self):
        self.step()
        spec = {"run": "pilot"}
        with TemporaryDirectory() as folder:
            path = Path(folder)/"last.pt"
            save(path, self.models, self.options, spec, self.p)
            self.step()
            states = [fingerprint(m) for m in self.models.values()]
            progress = deepcopy(self.p)
            self.models, self.options = initialize(self.original)
            with self.assertRaises(ValueError):
                restore(path, self.models, self.options, {"run": "other"})
            self.p = restore(path, self.models, self.options, spec)
            self.step()
            self.assertEqual(self.p, progress)
            self.assertEqual([fingerprint(m) for m in self.models.values()], states)

    def test_interrupt_before_update_leaves_all_students_intact(self):
        count_down = iter([False]*12+[True])
        self.assertIsNone(self.step(lambda: next(count_down)))
        self.assertEqual(start(), self.p)
        self.assertEqual({fingerprint(m) for m in self.models.values()}, {fingerprint(self.original)})
        self.assertTrue(all(not opt.state for opt in self.options.values()))

    def test_signature_and_tallies(self):
        sequence = selection(range(18618), 18432)
        with patch.dict("os.environ", REUSE_COMMIT="a"*40):
            spec = signature(sequence, self.original)
            with self.assertRaises(ValueError):
                signature(sequence[::-1], self.original)
        self.assertEqual(spec["initial_sha256"], fingerprint(self.original))
        self.assertEqual(spec["arms"], list(RULES))
        p = read_reply(self.target, ROW, 0, TOY)
        stats, _ = count(p, ROW, 0, "trace")
        self.assertEqual((stats["rows"], stats["primary_positions"], stats["candidate_rows"]), (10, 4, 0))
        v = {k: dict(windows=128, possible=887, matched=0) for k in RULES}
        full = dict(step=256, validated=256, curve={str(s): deepcopy(v) for s in MILESTONES},
                    tokens=3235040, anchors=129260, rows=897637, auxiliary_anchors=640000,
                    auxiliary_rows=4480000, with_extra=2000, primary_positions=650000,
                    combined_positions=2000000, candidate_total=100000, candidate_rows=300000000)
        check_final(full)
        for k in ("tokens", "rows", "auxiliary_rows", "candidate_rows", "combined_positions"):
            with self.assertRaises(ValueError):
                check_final(dict(full, **{k: 0}))
        full["curve"]["0"]["repeat"]["matched"] = 1
        with self.assertRaises(ValueError):
            check_final(full)
