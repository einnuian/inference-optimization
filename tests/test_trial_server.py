"""Validate optimized and eager-debug serving commands and GPU monitor management."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines"))
import trial_server as server
import trial_sequence as sequence
from trial_recorder import TARGET_REVISION


class TrialServerCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.target = self.root / "cache/huggingface/hub/target"
        self.draft = self.root / "cache/huggingface/hub/draft"
        self.target.mkdir(parents=True)
        self.draft.mkdir(parents=True)
        self.bundle = {"target_revision": TARGET_REVISION, "context_length": 3328}

    def test_sglang_defaults_enable_cuda_graphs_and_overlap_schedule(self):
        with mock.patch("qualify_sglang.require_snapshot", side_effect=[
            (self.target, {"target": "meta"}),
            (self.draft, {"draft": "eagle3"}),
        ]):
            command, env, _ = server.server_command("eagle3", self.root, self.bundle, 31000, max_concurrency=4)
        self.assertNotIn("--cuda-graph-backend-decode", command)
        self.assertNotIn("--cuda-graph-backend-prefill", command)
        self.assertNotIn("--disable-overlap-schedule", command)
        self.assertIn("--disable-radix-cache", command)
        index = command.index("--max-running-requests")
        self.assertEqual(command[index + 1], "4")
        self.assertEqual(env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"], "1")

    def test_sglang_eager_debug_mode_restores_legacy_disabled_flags(self):
        with mock.patch("qualify_sglang.require_snapshot", return_value=(self.target, {"target": "meta"})):
            command, _, _ = server.server_command(
                "ar-sglang", self.root, self.bundle, 31000, serving_mode="eager-debug", enable_prefix_cache=True)
        self.assertIn("--cuda-graph-backend-decode", command)
        self.assertIn("--disable-overlap-schedule", command)
        self.assertNotIn("--disable-radix-cache", command)

    def test_vllm_defaults_enable_compilation_and_cuda_graphs(self):
        with mock.patch("qualify_hspec.require_snapshot", side_effect=[
            (self.target, {"target": "meta"}),
            (self.draft, {"draft": "peagle"}),
        ]):
            command, env, _ = server.server_command("peagle", self.root, self.bundle, 31000, max_concurrency=2)
        self.assertNotIn("--enforce-eager", command)
        self.assertNotIn("--compilation-config", command)
        self.assertIn("--no-enable-prefix-caching", command)
        index = command.index("--max-num-seqs")
        self.assertEqual(command[index + 1], "2")
        self.assertEqual(env["VLLM_USE_V2_MODEL_RUNNER"], "0")

    def test_vllm_eager_debug_mode_keeps_eager_flags_only_when_explicit(self):
        with mock.patch("qualify_hspec.require_snapshot", return_value=(self.target, {"target": "meta"})):
            command, _, _ = server.server_command(
                "ar-vllm-v1", self.root, self.bundle, 31000, serving_mode="eager-debug")
        self.assertIn("--enforce-eager", command)
        self.assertIn("--compilation-config", command)

    def test_invalid_serving_mode_or_concurrency_fails(self):
        with self.assertRaises(ValueError):
            server.server_command("ar-sglang", self.root, self.bundle, 31000, serving_mode="invalid")
        with self.assertRaises(ValueError):
            server.server_command("ar-sglang", self.root, self.bundle, 31000, max_concurrency=0)

    def test_managed_gpu_monitor_starts_and_stops_cleanly(self):
        out = self.root / "gpu-memory.jsonl"
        log = self.root / "gpu-memory.log"
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        with mock.patch.object(sequence.subprocess, "Popen", return_value=fake_proc) as popen, \
                mock.patch.object(sequence, "stop_server", autospec=True) as stop:
            with sequence.managed_gpu_monitor(ROOT / "baselines", "GPU-test", out, log, enabled=True) as path:
                self.assertEqual(path, str(out))
            self.assertEqual(popen.call_count, 1)
            self.assertIn("trial_resources.py", popen.call_args.args[0][1])
            stop.assert_called_once_with(fake_proc)

    def test_managed_gpu_monitor_skips_when_disabled(self):
        with mock.patch.object(sequence.subprocess, "Popen") as popen:
            with sequence.managed_gpu_monitor(ROOT / "baselines", "GPU-test", self.root / "a", self.root / "b", enabled=False) as path:
                self.assertIsNone(path)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
