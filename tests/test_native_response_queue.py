import json
from pathlib import Path
import tempfile
import unittest

from training.candidate_retention import sha_file
from training.cluster.run_native_responses import checked_measurement


class NativeResponseQueueTests(unittest.TestCase):
    def fixture(self, folder):
        identity = dict(method="dspark", law="greedy", target_revision="a" * 40,
                        candidate_sha256="b" * 64, export_receipt_sha256="c" * 64,
                        panel_sha256="d" * 64)
        run = dict(identity, cap=2048, repeats=2, rows=32, warmup=2,
                   target_temperature=1.0, sampling_temperature=0.0, gpu_count=1,
                   gpu_uuid="f8b66378-339e-4a40-bbe4-d43b3cc646c9")
        summary = dict(requests_per_arm=64, greedy_mismatches=[], greedy_pairs=64)
        for name, content in (("run.json", run), ("summary.json", summary)):
            (folder / name).write_text(json.dumps(content))
        (folder / "responses.jsonl").write_text('{"fixture":"raw timed responses"}\n')
        complete = dict(status="passed", method="dspark", law="greedy",
                        export_receipt_sha256=identity["export_receipt_sha256"],
                        gpu_uuid=run["gpu_uuid"], files={name: sha_file(folder / name)
                            for name in ("run.json", "summary.json", "responses.jsonl")})
        (folder / "complete.json").write_text(json.dumps(complete))
        return identity

    def test_rejects_different_checkpoint_and_changed_raw_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            identity = self.fixture(folder)
            self.assertEqual(checked_measurement(folder, identity), sha_file(folder / "complete.json"))
            with self.assertRaisesRegex(ValueError, "registered comparison"):
                checked_measurement(folder, {**identity, "candidate_sha256": "e" * 64})
            (folder / "responses.jsonl").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                checked_measurement(folder, identity)

    def test_rejects_partial_comparison_and_greedy_failure(self):
        for change in ({"requests_per_arm": 63}, {"greedy_mismatches": [{"id": "prompt-1"}]}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                identity = self.fixture(folder)
                summary = json.loads((folder / "summary.json").read_text())
                summary.update(change)
                (folder / "summary.json").write_text(json.dumps(summary))
                complete = json.loads((folder / "complete.json").read_text())
                complete["files"]["summary.json"] = sha_file(folder / "summary.json")
                (folder / "complete.json").write_text(json.dumps(complete))
                with self.assertRaisesRegex(ValueError, "paired evidence"):
                    checked_measurement(folder, identity)


if __name__ == "__main__":
    unittest.main()
