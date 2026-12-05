import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from training.candidate_retention import sha_file, write_json
from training.export_native import check_reload, restore_candidate
from training.native_export_contract import METHODS, RECEIPT, TARGET, export_files, read, selected_identity, verify_export


class SmallDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.trained = nn.Parameter(torch.tensor([1.5], dtype=torch.bfloat16))
        self.frozen = nn.Parameter(torch.tensor([2.0], dtype=torch.bfloat16), requires_grad=False)

    @classmethod
    def from_pretrained(cls, directory, *, local_files_only, dtype):
        assert local_files_only and dtype == torch.bfloat16
        draft = cls()
        draft.load_state_dict(torch.load(directory / "state.pt", weights_only=True))
        return draft


class NativeExportTests(unittest.TestCase):
    def fixture(self, folder, method):
        run = folder / (method + "-s42")
        run.mkdir()
        name = "epoch-01.pt"
        selected = {"candidate": name, "epoch": 1}
        (run / name).write_bytes(b"actual trained candidate")
        digest = sha_file(run / name)
        (run / "candidate-records").mkdir()
        write_json(run / "candidate-records" / (name + ".json"),
                   {"state": "validated", "candidate": name, "sha256": digest})
        write_json(run / "selected.json", selected)
        write_json(run / "run.json", {"method": method, "teacher_revision": TARGET, "purpose": "study"})
        write_json(run / "execution-plan.json", {"arm": method, "source_commit": "a"*40})
        write_json(run / "training-complete.json",
                   {"status": "passed", "teacher_revision": TARGET, "arm": method, "selection": selected,
                    "candidate": name, "sha256": digest, "source_commit": "a"*40,
                    "signature_sha256": sha_file(run / "run.json"), "plan_sha256": sha_file(run / "execution-plan.json")})
        export = run / "export"
        export.mkdir()
        write_json(export / "config.json", {"method": method})
        (export / "model.safetensors").write_bytes(b"serialized fixture")
        write_json(export / RECEIPT, {**selected_identity(run, method), "status":"passed",
                                     "file_sha256":export_files(export)})
        return run, export

    def test_four_native_selections_and_file_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            for method in METHODS:
                with self.subTest(method=method):
                    run, export = self.fixture(Path(temp), method)
                    self.assertEqual(verify_export(export,run_dir=run,method=method)["candidate"], "epoch-01.pt")
                    (export / "model.safetensors").write_bytes(b"substituted")
                    with self.assertRaisesRegex(ValueError, "files changed"):
                        verify_export(export, run_dir=run, method=method)

    def test_reject_changed_selection_or_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            run, export = self.fixture(Path(temp), "dspark")
            (run / "epoch-01.pt").write_bytes(b"another candidate")
            with self.assertRaisesRegex(ValueError, "candidate changed"):
                verify_export(export, run_dir=run, method="dspark")
            done = read(run / "training-complete.json")
            write_json(run / "training-complete.json", {**done, "arm":"dflash"})
            with self.assertRaisesRegex(ValueError, "disagree"):
                verify_export(export, run_dir=run, method="dspark")

    def test_trained_and_target_weights_survive_serialization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            draft = SmallDraft()
            restore_candidate(draft, {"weights":{"trained":torch.tensor([3.5])}})
            self.assertEqual(draft.trained.item(), 3.5)
            self.assertEqual(draft.frozen.item(), 2.)
            state = draft.state_dict()
            torch.save(state, path / "state.pt")
            check_reload(draft, path)
            torch.save({**state,"frozen":torch.zeros_like(draft.frozen)}, path/"state.pt")
            with self.assertRaisesRegex(ValueError,"frozen"):
                check_reload(draft,path)
