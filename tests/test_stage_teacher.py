"""Exercise private model staging with a small stand-in for the pinned model."""
from pathlib import Path
from unittest import TestCase, mock
import tempfile
import json
import hashlib
from training.reuse import stage_teacher as s


class StageTeacher(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "scratch"
        self.model = self.root / s.REVISION
        self.model.mkdir()
        for key in s.LINKS:
            (self.root / key).mkdir()
        (self.model / "a.bin").write_bytes(b"pinned")
        self.data = {"revision": s.REVISION, "path": str(self.model),
                     "model_id": "Qwen/Qwen3-8B",
                     "verified_sha256": {"a.bin": hashlib.sha256(b"pinned").hexdigest()}}

    def prepare(self, record=None):
        raw = json.dumps(self.data).encode()
        (self.root / "teacher-snapshot.json").write_bytes(raw)
        with mock.patch.object(s, "RECORD", record or hashlib.sha256(raw).hexdigest()):
            return s.prepare(self.root, self.target)

    def test_isolated_copy_preserves_persistent_root(self):
        self.assertEqual(self.prepare(), 6)
        snapshot = json.loads((self.target / "teacher-snapshot.json").read_text())
        model = Path(snapshot["path"])
        self.assertEqual(model, (self.target / s.REVISION).resolve())
        self.assertFalse((model / "a.bin").samefile(self.model / "a.bin"))
        self.assertEqual((model / "a.bin").read_bytes(), b"pinned")
        self.assertEqual((model / "a.bin").stat().st_mode & 0o777, 0o400)
        self.assertEqual(snapshot, dict(self.data, path=str(model)))
        for key in s.LINKS:
            self.assertTrue((self.target / key).samefile(self.root / key))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_unknown_receipt(self):
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.prepare("0" * 64)

    def test_modified_source(self):
        (self.model / "a.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            self.prepare()
        self.assertFalse((self.target / "teacher-snapshot.json").exists())

    def test_reject_traversal(self):
        self.data["verified_sha256"] = {"../a.bin": ""}
        with self.assertRaisesRegex(ValueError, "file name"):
            self.prepare()

    def test_not_enough_space(self):
        with mock.patch.object(s.shutil, "disk_usage", return_value=mock.Mock(free=1)):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertFalse(self.target.exists())
