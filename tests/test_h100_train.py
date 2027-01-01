"""Exercise the training loop with small paired data and real disk restarts."""
import copy
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.reuse import h100_train as t, h100_state as st
from training.reuse.artifacts import read
from training.reuse.l40s_spine import DSpine, Preset
from test_h100_models import Teacher


class Rows:
    summary = {"conversations": 8}

    def __len__(self):
        return 8

    def row(self, idx, device):
        return (torch.arange(16, device=device)[None] + idx,
                torch.tensor([[0, 1, 1, 1, 1, 1, 0, 0] + [1] * 8], device=device))


class LoopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.h = "7" * 64
        self.result = dict(panel_sha256=self.h, truth_sha256=self.h, windows=128)
        self.args = SimpleNamespace(method="dspine", until=4, resume=False, out=self.folder)
        for ctx in (patch.object(st, "BATCH", 2),
                    patch.object(st, "SAVES", (1, 3)),
                    patch.object(t, "VALIDATE", (0, 1, 3)),
                    patch.object(t, "CHECKS", {}),
                    patch.object(t, "stress"),
                    patch.object(t, "require_space", return_value={}),
                    patch.object(st, "require_space", return_value={}),
                    patch.object(t.matched_eval, "evaluate", return_value=self.result),
                    patch.object(t.torch.cuda, "synchronize"), patch.object(t, "STOP", None)):
            ctx.start()
            self.addCleanup(ctx.stop)
        torch.manual_seed(22)
        self.teacher = Teacher().eval().requires_grad_(False)
        cfg = Preset(width=16, vocab=37, ffn=32, heads=2, kv_heads=1, taps=(0, 2),
                     layers=2, rank=6, message=4, mask_id=36, slots=8, anchors=512, top_k=5)
        self.original = DSpine(self.teacher, "cpu", cfg, share_frozen=True)

    def execute(self, warning=None):
        model = copy.deepcopy(self.original)
        update = st.Update(model)
        events = []

        def emit(**event):
            events.append(event["event"])
            if warning and event["event"] == "update" and event["step"] == warning:
                t.interrupt(signal.SIGUSR1, None)

        result = t.run(self.args, {}, model, self.teacher, Rows(), None, None, update, emit)
        return update, result, events

    def test_warning_then_disk_resume(self):
        self.args.out = self.folder / "full"
        self.args.out.mkdir()
        uninterrupted, again, events = self.execute()
        self.assertFalse(again)
        self.assertIn("reloaded", events)
        self.assertEqual(events[-1], "paused")
        self.args.out = self.folder
        _, again, events = self.execute(2)
        self.assertTrue(again)
        self.assertEqual(read(self.folder / "latest.json")["step"], 2)
        t.STOP = None
        self.args.resume = True
        resumed, again, events = self.execute()
        self.assertFalse(again)
        self.assertEqual(events[-1], "paused")
        torch.testing.assert_close(resumed.master, uninterrupted.master, atol=0, rtol=0)
        torch.testing.assert_close(resumed.opt.state_dict(), uninterrupted.opt.state_dict(), atol=0, rtol=0)
        a, b = (read(path / "exposure.json")["progress"] for path in (self.folder, self.folder / "full"))
        for key in ("counts", "batches", "validations"):
            self.assertEqual(a[key], b[key])

    def test_kill_on_either_side_of_milestone(self):
        self.args.out = self.folder / "full"
        self.args.out.mkdir()
        uninterrupted, _, _ = self.execute()
        target = read(self.args.out / "fixed-00003.json")
        frozen = st.load_verified(self.args.out, target)
        freeze = st.freeze
        for published in (False, True):
            with self.subTest(published=published):
                self.args.resume = False
                folder = self.args.out = self.folder / str(published)
                folder.mkdir()

                def fail(directory, signature, p, update):
                    if p["step"] != 3:
                        return freeze(directory, signature, p, update)
                    if published:
                        freeze(directory, signature, p, update)
                    raise OSError("simulated power loss")

                receipt = folder / "fixed-00003.json"
                with patch.object(st, "freeze", side_effect=fail), self.assertRaises(OSError):
                    self.execute()
                self.assertEqual(read(folder / "latest.json")["step"], 3)
                self.assertEqual(receipt.exists(), published)
                self.args.resume = True
                with patch.object(t, "apply_batch", wraps=t.apply_batch) as apply:
                    resumed, _, _ = self.execute()
                self.assertEqual([c.args[-1] for c in apply.call_args_list], [4])
                saved = st.load_verified(folder, read(receipt))
                self.assertEqual(saved["header"], frozen["header"])
                for key in ("model", "codes"):
                    torch.testing.assert_close(saved[key], frozen[key], atol=0, rtol=0)
                torch.testing.assert_close(resumed.master, uninterrupted.master, atol=0, rtol=0)
                torch.testing.assert_close(resumed.opt.state_dict(), uninterrupted.opt.state_dict(),
                                           atol=0, rtol=0)

    def test_recover_after_latest_before_exposure(self):
        write = t.write_json

        def fail(path, payload):
            if path.name == "exposure.json" and payload["progress"]["step"] == 3:
                raise OSError("simulated power loss")
            write(path, payload)

        with patch.object(t, "write_json", side_effect=fail), self.assertRaises(OSError):
            self.execute()
        latest = read(self.folder / "latest.json")
        self.assertEqual(latest["step"], 3)
        self.assertEqual(read(self.folder / "exposure.json")["progress"]["step"], 1)
        self.assertFalse((self.folder / "fixed-00003.json").exists())
        self.args.resume, self.args.until = True, 3
        with patch.object(t, "apply_batch", side_effect=AssertionError("duplicate update")):
            self.execute()
        exposure = read(self.folder / "exposure.json")
        self.assertEqual(exposure["progress_sha256"], latest["progress_sha256"])
        self.assertEqual(exposure["progress"], st.load_verified(self.folder, latest)["progress"])
        self.assertTrue((self.folder / "fixed-00003.json").exists())

    def test_interruption_without_an_update(self):
        t.STOP = signal.SIGTERM
        with self.assertRaises(SystemExit) as signal_error:
            self.execute()
        self.assertEqual(signal_error.exception.code, 75)
        self.assertEqual(read(self.folder / "latest.json")["step"], 0)

    def test_directory_safety_and_order(self):
        with self.assertRaises(FileNotFoundError):
            t.claim(self.folder, True)
        with self.assertRaises(FileExistsError):
            t.claim(self.folder, False)
        with self.assertRaisesRegex(ValueError, "earlier validation"):
            t.audit(dict(step=3, validations={}))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            t.audit(dict(step=0, validations={"0": {}}))
        with self.assertRaisesRegex(ValueError, "Supply Compact"):
            t.aligned_reference(None, {"method": "dspark"}, 4)

    def test_eligible_stress_record(self):
        class StressRows:
            _index = np.array([[0, 4096], [4096, 4096]])

            def row(self, i, device):
                mask = torch.zeros(1, 4096, dtype=torch.long)
                mask[:, -(14 if i == 0 else 3900):] = 1
                return torch.zeros_like(mask), mask

        self.assertEqual(len(t.data.sample(StressRows().row(0, "cpu")[1], 42)), 13)
        self.assertEqual(len(t.data.sample(StressRows().row(1, "cpu")[1], 42)), 512)
