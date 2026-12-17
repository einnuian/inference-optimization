import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.cluster import completed_study as study


class CompletedStudyTests(unittest.TestCase):
    def test_matched_exposure_and_source_split(self):
        root = Path("/campaign")
        for method in study.METHODS:
            arm, directory, run = study.paths(root, method)
            self.assertEqual(directory, root / "data/local-round1")
            self.assertEqual(run, root / "study-local-round1" / f"{method}-s42")
            args, exposure = study.pilot.optimizer_command(
                root, arm, run, directory, {"training_eligibility": {"eligible_turns": 1024}})
            self.assertEqual(exposure["optimizer_steps_each_method"], 4)
            self.assertIn(str(directory / "validation-selection.jsonl"), args)
            if method == "experiment2":
                self.assertEqual(args[args.index("--warmup-steps")+1], "2")
                self.assertEqual(args[args.index("--joint-steps")+1], "2")
                self.assertEqual(args[args.index("--refresh-anchors")+1], "8")
                self.assertIn("teacher_forced", args)
            else:
                self.assertEqual(args[args.index("--epochs")+1], "2")
                self.assertEqual(args[args.index("--global-batch")+1], "512")

    def test_input_identity_rejects_changed_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, directory, _ = study.paths(root, "experiment2")
            directory.mkdir(parents=True)
            blobs = {"train.jsonl": b"train", "validation-selection.jsonl": b"validation"}
            for name, data in blobs.items():
                (directory / name).write_bytes(data)
            (directory / "manifest.json").write_bytes(b"{}")
            evidence = {"status":"passed", "target_revision":study.pilot.TARGET, "rung":"local-round1",
                        "screened_manifest_sha256": hashlib.sha256(b"{}").hexdigest(),
                        "file_sha256": {k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}}
            (directory.parent / "local-round1-training-inputs.json").write_text(json.dumps(evidence))
            self.assertEqual(study.pilot.input_data(root, directory), evidence)
            (directory / "train.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed screened"):
                study.pilot.input_data(root, directory)

    def test_interruption_reuses_registered_run_and_propagates_status(self):
        root = Path("/campaign")
        source = root / "source-releases" / ("a"*40)
        with patch.object(study.Path, "cwd", return_value=source), \
             patch.object(study, "pinned_environment", return_value={}), \
             patch.object(study.pilot, "train", return_value=75) as trainer:
            for _ in range(2):
                self.assertEqual(study.execute("train", root, "experiment2"), 75)
            expected = (root, *study.paths(root, "experiment2"))
            self.assertEqual([call.args for call in trainer.call_args_list], [expected, expected])
