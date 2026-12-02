"""Exercise actual sampler process shutdown without GPU access."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
import trial_sequence as sequence


class MonitorLifecycleTests(unittest.TestCase):
    def test_process_is_reaped_on_success_failure_and_interruption(self):
        failures = [None, RuntimeError("workload failed"), sequence.SequenceInterrupted(signal.SIGTERM)]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ready = root / "ready"
                script = root / "trial_resources.py"
                script.write_text("import time\nfrom pathlib import Path\nPath(" + repr(str(ready)) + ").touch()\n"
                                  "try:\n while True: time.sleep(.05)\nexcept KeyboardInterrupt: pass\n")
                started = []
                real_popen = subprocess.Popen
                def launch(*args, **kwargs):
                    child = real_popen(*args, **kwargs)
                    started.append(child)
                    return child
                try:
                    with mock.patch.object(sequence.subprocess, "Popen", side_effect=launch):
                        with sequence.managed_gpu_monitor(root, "GPU-test", root / "samples", root / "log"):
                            deadline = time.monotonic() + 5
                            while not ready.exists() and time.monotonic() < deadline:
                                time.sleep(.01)
                            self.assertTrue(ready.exists())
                            if failure:
                                raise failure
                except BaseException as caught:
                    if failure is None:
                        raise
                    self.assertIs(caught, failure)
                else:
                    self.assertIsNone(failure)
                finally:
                    for child in started:
                        if child.poll() is None:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait(timeout=5)
                self.assertEqual(len(started), 1)
                self.assertEqual(started[0].returncode, 0)
                self.assertFalse(sequence.group_alive(started[0].pid))

    def test_sampler_exit_surfaces_on_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trial_resources.py").write_text("raise SystemExit(7)\n")
            started = []
            real_popen = subprocess.Popen
            def launch(*args, **kwargs):
                child = real_popen(*args, **kwargs)
                started.append(child)
                return child
            with mock.patch.object(sequence.subprocess, "Popen", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "code 7"):
                    with sequence.managed_gpu_monitor(root, "GPU-test", root / "samples", root / "log"):
                        started[0].wait(timeout=5)
            self.assertEqual(started[0].returncode, 7)

    def test_cleanup_failure_preserves_original_exception(self):
        error = RuntimeError("workload failed")
        child = mock.Mock()
        child.poll.return_value = None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(sequence.subprocess, "Popen", return_value=child), \
                    mock.patch.object(sequence, "stop_server", autospec=True, side_effect=RuntimeError("shutdown failed")):
                with self.assertWarnsRegex(RuntimeWarning, "shutdown failed"):
                    with self.assertRaises(RuntimeError) as caught:
                        with sequence.managed_gpu_monitor(root, "GPU-test", root / "samples", root / "log"):
                            raise error
            self.assertIs(caught.exception, error)
