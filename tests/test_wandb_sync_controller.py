"""Exercise the tracking allocation chain without contacting Slurm or W&B."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from training.cluster import wandb_sync_controller as controller


class TrackerControllerTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.folder = controller.directory(self.root)
        self.training_ledger = self.root / "queue/.continuation/ledger.json"
        self.training_ledger.parent.mkdir(parents=True)
        self.training_ledger.write_text('{"owned_h100_jobs":4}')
        self.jobs = []
        self.releases = []

    def tearDown(self):
        self.assertEqual(self.training_ledger.read_text(), '{"owned_h100_jobs":4}')

    def scheduler(self, command, *args):
        if command == "sbatch":
            self.jobs.append(args)
            return str(100 + len(self.jobs))
        if command == "squeue":
            return "PENDING|JobHeldUser" if not self.releases else "RUNNING|None"
        if command == "scontrol":
            state = json.loads((self.folder / "controller.json").read_bytes())
            self.assertEqual(state["submissions"]["tracker-2"]["job_id"], "102")
            self.releases.append(args)
            return ""
        self.fail(f"Unexpected scheduler call {command}")

    def arm(self):
        with patch.object(controller.dispatch, "command", side_effect=self.scheduler), redirect_stdout(StringIO()):
            controller.arm(self.root)

    def test_retry_reuses_the_held_job_and_registered_successor(self):
        self.arm()
        self.arm()
        self.assertEqual(len(self.jobs), 2)
        self.assertIn("--hold", self.jobs[0])
        self.assertIn("--dependency=afterany:101", self.jobs[1])
        self.assertEqual(self.releases, [("release", "101")])
        with patch.object(controller.dispatch, "command", side_effect=self.scheduler), redirect_stdout(StringIO()):
            self.assertTrue(controller.ensure_successor(self.root, 1, "101"))
            self.assertTrue(controller.ensure_successor(self.root, 2, "102"))
            self.assertTrue(controller.ensure_successor(self.root, 2, "102"))
        self.assertEqual(len(self.jobs), 3)
        self.assertIn("--dependency=afterany:102", self.jobs[2])

    def test_uncertain_successor_keeps_initial_job_held(self):
        def rejected(command, *args):
            if command == "sbatch" and "--dependency=afterany:101" in args:
                raise RuntimeError("Scheduler confirmation unavailable")
            return self.scheduler(command, *args)

        with patch.object(controller.dispatch, "command", side_effect=rejected), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "successor"):
                controller.arm(self.root)
        self.assertEqual(self.releases, [])
        self.assertEqual(len(self.jobs), 1)

    def test_unregistered_job_cannot_submit(self):
        with patch.object(controller.dispatch, "command", side_effect=AssertionError("Unexpected scheduler call")):
            for job in (None, "", "999"):
                with self.subTest(job=job), self.assertRaises(controller.UnregisteredTracker):
                    controller.ensure_successor(self.root, 1, job)

    def test_stop_files_end_the_chain_before_another_submission(self):
        self.arm()
        for flag in (self.folder / "STOP", self.root / "STOP"):
            with self.subTest(flag=flag), patch.object(controller.dispatch, "command", side_effect=AssertionError):
                flag.touch()
                self.assertFalse(controller.ensure_successor(self.root, 2, "102"))
                flag.unlink()

    def test_completed_publication_prevents_the_prearmed_successor_from_rearming(self):
        self.arm()
        with patch.object(controller, "completed", return_value=True), patch.object(controller.dispatch, "command", side_effect=AssertionError):
            self.assertFalse(controller.ensure_successor(self.root, 2, "102"))
        self.assertTrue(json.loads((self.folder / "controller.json").read_bytes())["complete"])

    def test_upload_failure_retries_in_the_same_allocation_after_arming_successor(self):
        self.arm()
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        calls = []

        def upload(root, event):
            self.assertIs(event, stop)
            state = json.loads((self.folder / "controller.json").read_bytes())
            self.assertEqual(state["submissions"]["tracker-3"]["job_id"], "103")
            calls.append(root)
            return 1

        with patch.object(controller.dispatch, "command", side_effect=self.scheduler), \
             patch.dict(controller.os.environ, {"SLURM_JOB_ID": "102"}), \
             patch.object(controller.threading, "Event", return_value=stop), \
             patch.object(controller.signal, "signal"), \
             patch.object(controller, "sync", side_effect=upload), redirect_stdout(StringIO()):
            self.assertEqual(controller.watch(self.root, 2), 0)
        self.assertEqual(calls, [self.root, self.root])
        self.assertEqual(len(self.jobs), 3)
        self.assertEqual([call.args for call in stop.wait.call_args_list], [(300,), (300,)])
        self.assertEqual(json.loads((self.folder / "controller-health.json").read_bytes())["sync_exit_code"], 1)

    def test_stopping_one_upload_signals_only_its_own_process_group(self):
        child = Mock(pid=8042)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("uploader", 30), 0]
        stop = Mock()
        stop.wait.return_value = True
        with patch.object(controller.subprocess, "Popen", return_value=child) as spawn, patch.object(controller.os, "killpg") as kill:
            self.assertEqual(controller.sync(self.root, stop), 75)
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])
        self.assertIn("training.sync_wandb", spawn.call_args.args[0])
        self.assertEqual([call.args for call in kill.call_args_list], [(8042, signal.SIGTERM), (8042, signal.SIGKILL)])
