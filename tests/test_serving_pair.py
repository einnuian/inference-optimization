import json
from pathlib import Path
import tempfile
import unittest

from training.cluster.run_serving_pair import digest, run_pair, stages, verified_pair


class ServingPairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.identity = {"method":"dspark", "target_revision":"a", "draft_revision":"b",
                         "packages":{"vllm":"x"}, "patched_build":"c", "inference_sha256":{"code":"d"},
                         "source_commit":"e"}
        self.gpu = "11111111-1111-1111-1111-111111111111"
        self.calls = []
        self.stop = {"signal":None}
        self.commands = stages("dspark", self.folder, self.folder, self.folder, "python")

    def execute(self, cmd):
        stage = cmd[3]
        self.calls.append(stage)
        expected = self.identity
        device = {k:expected[k] for k in ("method","target_revision","draft_revision","patched_build","packages")}
        device.update(code_sha256=expected["inference_sha256"], gpu_uuid=self.gpu, runner="V2",
                      speculative_method="dspark", cap=32)
        if stage == "compare":
            name = "serving-v2.passed"
            value = {"status":"passed", "identity":device,
                     "stage_sha256":[digest(self.folder / (n + ".json")) for n in ("ar", "draft")]}
        else:
            name = stage
            value = {"stage":stage, "identity":device, "rows":[{"prompt_ids":[1],"completion_ids":[2]}] * 2,
                     "traces":[{"rounds":[{"submitted":7}]}] * 2 if stage == "draft" else []}
        (self.folder / (name + ".json")).write_text(json.dumps(value))
        return 0

    def run_case(self, execute=None):
        return run_pair(self.folder, self.identity, self.commands, execute or self.execute, self.stop)

    def test_partial_pair_replays_both_arms_on_replacement_device(self):
        def preempt(argv):
            if argv[3] == "draft":
                return 75
            return self.execute(argv)
        self.assertEqual(self.run_case(preempt), 75)
        self.gpu = "22222222-2222-2222-2222-222222222222"
        self.assertEqual(self.run_case(), 0)
        self.assertEqual(self.calls, ["ar", "ar", "draft", "compare"])
        previous = json.loads((self.folder / "completed-pair.json").read_text())
        self.assertEqual(previous["gpu_uuid"], self.gpu)
        self.assertEqual(self.run_case(), 0)
        self.assertEqual(len(self.calls), 4)

    def test_changed_raw_evidence_or_upstream_identity_invalidates_completed_pair(self):
        self.assertEqual(self.run_case(), 0)
        self.identity["source_commit"] = "changed"
        with self.assertRaisesRegex(ValueError,"Previously completed"):
            self.run_case()
        self.identity["source_commit"] = "e"
        path = self.folder / "draft.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError,"receipt differs"):
            self.run_case()

    def test_mismatched_physical_devices_and_failed_stage(self):
        def fail(argv):
            if argv[3] == "draft":
                return 19
            return self.execute(argv)
        self.assertEqual(self.run_case(fail), 19)
        self.assertEqual(self.calls, ["ar"])
        self.gpu = "22222222-2222-2222-2222-222222222222"
        self.execute(self.commands[1])
        self.execute(self.commands[2])
        with self.assertRaisesRegex(ValueError,"receipt differs"):
            verified_pair(self.folder, self.identity)


if __name__ == "__main__":
    unittest.main()
