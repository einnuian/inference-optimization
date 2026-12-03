from pathlib import Path
import json
import tempfile
import unittest
from types import SimpleNamespace

from training.candidate_retention import CandidateRetention, write_json
from training.screened_inputs import checked_manifest


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.retention = CandidateRetention(self.run, True)
        self.best = self.run / "selected.json"

    def add(self, name, score):
        self.retention.reserve(name)
        (self.run / name).write_bytes(name.encode())
        self.retention.validated(name, {"loss": score})

    def test_prune_after_selected_and_durable_optimizer(self):
        self.add("epoch-01.pt", 4)
        self.add("epoch-02.pt", 5)
        (self.run / "latest.pt").write_bytes(b"optimizer")
        write_json(self.best, {"candidate": "epoch-01.pt"})
        self.retention.prune(self.best, 1)
        self.assertTrue((self.run / "epoch-02.pt").exists())
        self.retention.prune(self.best, 2)
        self.assertTrue((self.run / "epoch-01.pt").exists())
        self.assertFalse((self.run / "epoch-02.pt").exists())
        self.assertEqual((self.run / "latest.pt").read_bytes(), b"optimizer")
        self.assertEqual(json.loads(self.retention.record_path("epoch-02.pt").read_text())["validation"]["loss"], 5)
        self.retention.prune(self.best, 2)

    def test_winner_ahead_of_optimizer_preserves_prior_selected_model(self):
        self.add("epoch-01.pt", 4)
        self.add("epoch-02.pt", 3)
        write_json(self.best, {"candidate": "epoch-02.pt"})
        self.retention.prune(self.best, 1)
        self.assertTrue((self.run / "epoch-01.pt").exists())
        self.retention.prune(self.best, 2)
        self.assertFalse((self.run / "epoch-01.pt").exists())

    def test_pending_or_unmanaged_weights_survive(self):
        self.add("epoch-01.pt", 4)
        self.retention.reserve("epoch-02.pt")
        (self.run / "epoch-02.pt").write_bytes(b"pending")
        (self.run / "epoch-10.pt").write_bytes(b"user data")
        write_json(self.best, {"candidate": "epoch-01.pt"})
        self.retention.prune(self.best, 10)
        with self.assertRaises(FileExistsError):
            self.retention.reserve("epoch-10.pt")
        self.assertTrue((self.run / "epoch-02.pt").exists())
        self.assertTrue((self.run / "epoch-10.pt").exists())

    def test_modified_candidate_blocks_deletion_and_resume_recovers_retiring(self):
        self.add("epoch-01.pt", 4)
        self.add("epoch-02.pt", 3)
        write_json(self.best, {"candidate": "epoch-02.pt"})
        first = self.run / "epoch-01.pt"
        first.write_bytes(b"x" * len(first.name))
        with self.assertRaises(RuntimeError):
            self.retention.prune(self.best, 2)
        self.assertTrue(first.exists())
        path = self.retention.record_path(first.name)
        record = json.loads(path.read_text())
        record["state"] = "retiring"
        write_json(path, record)
        first.unlink()
        self.retention.prune(self.best, 2)
        self.assertEqual(json.loads(path.read_text())["state"], "retired")

    def test_corrupt_winner_preserves_previous_weights(self):
        self.add("epoch-01.pt", 4)
        self.add("epoch-02.pt", 3)
        winner = self.run / "epoch-02.pt"
        write_json(self.best, {"candidate": winner.name})
        winner.write_bytes(b"x" * winner.stat().st_size)
        with self.assertRaises(RuntimeError):
            self.retention.prune(self.best, 2)
        self.assertTrue((self.run / "epoch-01.pt").exists())

    def test_study_requires_same_screened_files(self):
        class Rows(SimpleNamespace):
            def __len__(self):
                return 1
        train = Rows(path=self.run / "train.jsonl", sha256="a"*64, revision="r", split="train")
        val = Rows(path=self.run / "validation-selection.jsonl", sha256="b"*64, revision="r", split="validation_selection")
        manifest = {"core": {"format": 1, "target_revision": "r", "frozen_benchmark_inventory_sha256": "c"*64,
                             "generation_policy": {"law": "pinned"}}, "generation_exports": [{}],
                    "coverage_status": "registered-native-protocol", "rung": "100k",
                    "files": {train.path.name: train.sha256, val.path.name: val.sha256},
                    "splits": ["train", "validation_selection"],
                    "totals": {split: {"surviving_turns": 1} for split in ["train", "validation_selection"]}}
        write_json(self.run / "manifest.json", manifest)
        self.assertEqual(checked_manifest(train, val)["rung"], "100k")
        train.sha256 = "f"*64
        with self.assertRaises(ValueError):
            checked_manifest(train, val)
