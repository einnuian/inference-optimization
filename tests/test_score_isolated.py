"""Reject detached GPU identities, changed inputs and altered completion files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_score_deploy_report import fixtures
from training.candidate_retention import sha_file, write_json
from training.reuse import score_isolated as module
from training.reuse.artifacts import digest, read


class TestIsolated(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = f = Path(tmp.name)/("b"*40)/"A6000-512-0"
        f.mkdir(parents=True)
        data, blocks, rows = fixtures()
        data.update(paths={"target": "/snapshots/qwen"}, labels=[str(i) for i in range(8)])
        self.data = data
        write_json(f/"requests.json", data)
        write_json(f/"checks.json", {"example": 1})
        for file, records in (("blocks", blocks), ("answers", rows)):
            with (f/(file+".jsonl")).open("w") as stream:
                for r in records:
                    module.append(stream, r)
        info = dict(gpu=module.GPUS["A6000"], uuid="identity", slurm="512", target="qwen", release="b"*40)
        self.note = dict(identity=info, requests=digest(data), answers=sha_file(f/"answers.jsonl"),
                         blocks=sha_file(f/"blocks.jsonl"), checks=sha_file(f/"checks.json"))
        write_json(f/"complete.json", self.note)
        self.items = [SimpleNamespace(ids=[j, 9], gold="42", index=j) for j in range(32)]

    def replay(self):
        f = self.folder
        args = SimpleNamespace(out=f, study="study", root="root")
        tok = SimpleNamespace(decode=lambda *a, **kw: r"\boxed{42}")
        with patch.object(module, "run"), patch.object(module, "requests", return_value=self.data), \
                patch.object(module, "verified", return_value=self.items), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            module.main(args)

    def test_readback_grades_every_trial(self):
        self.replay()
        note = read(self.folder/"scored.json")
        for name, n in (("summary.csv", 27), ("deployments.csv", 108)):
            src = self.folder/name
            self.assertEqual(note["tables"][name], sha_file(src))
            self.assertEqual(len(src.read_text().splitlines()), n+1)

    def test_different_allocation_or_edited_file(self):
        info = self.note["identity"]
        for k, v in (("gpu", module.GPUS["H100"]), ("slurm", "513"), ("release", "f"*40),
                     ("uuid", ""), ("target", "other")):
            write_json(self.folder/"complete.json", dict(self.note, identity={**info, k: v}))
            with self.assertRaisesRegex(ValueError, "allocation"):
                self.replay()
        write_json(self.folder/"complete.json", self.note)
        self.items[3].ids = [999]
        with self.assertRaisesRegex(ValueError, "Grading"):
            self.replay()
        (self.folder/"answers.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.replay()
