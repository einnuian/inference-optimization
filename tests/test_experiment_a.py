"""Check Experiment A's data identity, pause, continuation and comparison guards."""
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch
import torch

from test_l40s_spine import Teacher, SMALL
from training.reuse import experiment_a as a
from training.reuse.l40s_spine import DSpine
from training.reuse.spine_pilot import Update
from dataclasses import replace


def turn():
    return dict(prompt_ids=[1, 2, 3], id="a", completion_ids=[4, 5, 6, 7],
                assistant_loss_mask=[0, 0, 0, 1, 1, 1, 1])


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = Teacher().eval().requires_grad_(False)
        self.cfg = replace(SMALL, slots=8, anchors=64)
        self.rows = [turn()]
        self.indices = [0]*16

    def model(self):
        return DSpine(self.teacher, "cpu", self.cfg, chunk=16, share_frozen=True)

    def test_work_identity(self):
        work = [a.example(turn(), i, "cpu")[-1] for i in range(8)]
        p = a.start_progress()
        a.record(p, work, None)
        self.assertEqual(p["counts"], [56, 24, 48])
        self.assertEqual(p["step"], 1)
        with self.assertRaises(ValueError):
            a.record(a.start_progress(), work[::-1], p["batches"])
        with patch.dict(a.CHECKS, {1: ((56, 24, 48), "incorrect")}):
            with self.assertRaises(ValueError):
                a.record(a.start_progress(), work, None)

    def test_reference_identity(self):
        with tempfile.TemporaryDirectory() as base:
            res = dict(windows=32, panel_sha256="p", truth_sha256="t")
            a.verify_panel(res, Path(base))
            a.verify_panel(dict(res, matched=14), Path(base))
            with self.assertRaises(ValueError):
                a.verify_panel(dict(res, truth_sha256="other"), Path(base))

    def test_resume_on_cpu_and_reproduce_update(self):
        model = self.model()
        trainer = Update(model)
        p = a.start_progress()
        work, _ = a.update_once("dspine", model, self.teacher, trainer, self.rows, self.indices, 1)
        a.record(p, work, None)
        a.probe("dspine", model, self.teacher, trainer, turn())
        self.assertTrue(all(x.grad is None for x in trainer.master.values()))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"resume.pt"
            a.atomic_save(file, a.state({"method": "dspine"}, p, model, trainer))
            saved = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
        a.update_once("dspine", model, self.teacher, trainer, self.rows, self.indices, 2)
        restored = self.model()
        runner = Update(restored)
        with self.assertRaises(ValueError):
            a.restore(saved, {"method": "compact"}, restored, runner)
        self.assertEqual(a.restore(saved, {"method": "dspine"}, restored, runner), p)
        a.update_once("dspine", restored, self.teacher, runner, self.rows, self.indices, 2)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, restored.state_dict()[k], rtol=0, atol=0)

    def test_four_staged_runs_and_statistics(self):
        events = []
        def evaluate(*args, count):
            return dict(windows=count, panel_sha256="panel", truth_sha256="qwen")
        def fake_update(method, model, teacher, trainer, rows, order, step):
            trainer.opt.zero_grad(set_to_none=True)
            for param in trainer.master.values():
                param.grad = torch.ones_like(param)
            trainer.step(step)
            return [a.example(turn(), 8*(step-1)+i, "cpu")[-1] for i in range(8)], {}
        with (tempfile.TemporaryDirectory() as d, patch.object(a, "STEPS", 65),
              patch.object(a, "SAVE", (64,65)), patch.object(a, "CHECKS", {}),
              patch.object(a, "build", side_effect=lambda *args: (self.model(), None)),
              patch.object(a, "probe", return_value={}), patch.object(a, "update_once", fake_update),
              patch.object(a.torch.cuda, "synchronize"), patch.object(a.matched_eval, "evaluate", evaluate)):
            reference = None
            for limit in (64,65):
                for method in a.METHODS:
                    p = a.boundaries(method, None, None, self.teacher, self.rows, [],
                        self.indices, 0, {}, Path(d), limit,
                        reference if method != "dspine" else None, lambda **x: events.append(x))
                    if method == "dspine":
                        reference = p["batches"]
                    self.assertEqual(a.warm_complete(Path(d)/method), limit == 64)
                    self.assertEqual(p["step"], limit)
                    self.assertEqual(p["batches"], reference)
                    self.assertTrue((Path(d)/method/f"fixed-{limit:04d}.pt").exists())
            self.assertEqual([e["method"] for e in events if e["event"] == "ready"], list(a.METHODS)*2)
            self.assertEqual(len([e for e in events if e["event"] == "update"]), 260)

    def test_partial_warmup_resumes_before_next_method(self):
        events = []
        update = a.update_once
        def interrupted(*args, **kwargs):
            a.interrupt(signal.SIGUSR1, None)
            return update(*args, **kwargs)
        with (tempfile.TemporaryDirectory() as d, patch.object(a, "STOP", None),
              patch.object(a, "build", side_effect=lambda *args: (self.model(), None)),
              patch.object(a, "probe", return_value={}), patch.object(a.torch.cuda, "synchronize"),
              patch.object(a, "update_once", interrupted),
              patch.object(a.matched_eval, "evaluate", return_value=dict(
                  windows=32, panel_sha256="panel", truth_sha256="truth"))):
            for expected in [1, 2]:
                a.STOP = None
                p = a.boundaries("dspine", None, None, self.teacher, self.rows, [], self.indices,
                                 0, {}, Path(d), 64, None, lambda **x: events.append(x))
                self.assertEqual(p["step"], expected)
                self.assertFalse(a.warm_complete(Path(d)/"dspine"))
            self.assertEqual([e["step"] for e in events if e["event"] == "ready"], [0, 1])

    def test_first_device_and_one_successor(self):
        with self.assertRaises(ValueError):
            a.gpu_family("NVIDIA H100 PCIe")
        for family, feature in a.FEATURES.items():
            self.assertEqual(a.gpu_family(a.GPUS[family]), family)
            with (tempfile.TemporaryDirectory() as d, patch.dict(a.os.environ, SLURM_JOB_ID="123"),
                  patch.object(a.subprocess, "check_output", return_value="456") as submit,
                  patch.object(a.subprocess, "run") as requeue):
                out = Path(d)/"release"/"123"
                out.mkdir(parents=True)
                a.bind_device(out, family, {"uuid": "card"})
                a.bind_device(out, family, {"uuid": "newcard"})
                submit.assert_not_called()
                wrong = "L40" if family == "L40S" else "L40S"
                with self.assertRaises(SystemExit):
                    a.bind_device(out, wrong, {"uuid": "changed"})
                a.continue_run(out, family)
                submit.assert_called_once()
                command = submit.call_args.args[0]
                self.assertIn("--dependency=afterany:123", command)
                self.assertIn(f"--gres=gpu:{feature}:1", command)
                self.assertIn(f"--constraint={feature}", command)
                self.assertEqual(command[-2:], [d, "123"])
                with patch.dict(a.os.environ, SLURM_JOB_ID="456"):
                    with self.assertRaises(RuntimeError):
                        a.bind_device(out, wrong, {"uuid": "changed"})
                    a.continue_run(out, family)
                    requeue.assert_called_once_with(["scontrol", "requeue", "456"], check=True)
