"""Reject incompatible experiments while preserving original result files."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
import trial_protocol as protocol
import trial_sequence as sequence
from trial_recorder import INPUT_SHA256, TARGET_REVISION
from protocol_fixtures import protocol_metadata


class TrialProtocolTests(unittest.TestCase):
    def metadata(self, configuration="eagle3"):
        return {**protocol_metadata("sglang"), "configuration": configuration,
                "prepared_sha256": "prepared", "target_revision": TARGET_REVISION,
                "input_sha256": INPUT_SHA256, "gpu_uuid": "GPU-one", "model": "hpml-target",
                "gpu_record": "GPU-one, NVIDIA L40S, driver",
                "repetitions": 3, "temperature": 0, "max_new_tokens": 2048}

    def test_method_arguments_can_differ_from_matched_ar(self):
        method, reference = self.metadata(), self.metadata("ar-sglang")
        method["server_settings"]["command"] += ["--speculative-algorithm", "EAGLE3"]
        protocol.require_compatible(method, reference)

    def test_pairs_reject_serving_mode_capacity_cache_runtime_and_source_changes(self):
        changes = [
            lambda m: m["server_settings"].update(serving_mode="eager-debug"),
            lambda m: m["server_settings"].update(max_concurrency=4),
            lambda m: m["server_settings"].update(prefix_cache_enabled=True),
            lambda m: m["server_settings"]["command"].extend(["--attention-backend", "other"]),
            lambda m: m["server_settings"]["environment"].update(ENGINE_RUNTIME="other"),
            lambda m: m["measurement_protocol"]["source_sha256"].update({"trial_server.py": "changed"}),
            lambda m: m["measurement_protocol"].update(client_concurrency=4),
            lambda m: m.update(phase="diagnostic"),
            lambda m: m.update(sglang_incremental=True),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                left, right = self.metadata(), self.metadata("ar-sglang")
                change(left)
                with self.assertRaises(ValueError):
                    protocol.require_compatible(left, right)

    def test_diagnostic_association_requires_same_configuration_and_engine(self):
        primary = self.metadata()
        diagnostic = copy.deepcopy(primary)
        diagnostic["phase"] = "diagnostic"
        protocol.require_compatible(diagnostic, primary, diagnostic_association=True)
        diagnostic["configuration"] = "dflash"
        with self.assertRaisesRegex(ValueError, "same configuration"):
            protocol.require_compatible(diagnostic, primary, diagnostic_association=True)

    def test_legacy_evidence_has_an_explicit_read_only_protocol(self):
        old = self.metadata()
        old.pop("measurement_protocol")
        old["recorder_sha256"] = protocol.LEGACY_RECORDER
        self.assertEqual(protocol.protocol_identity(old)["schema"], "legacy-first30-20261122")
        protocol.require_compatible(old, copy.deepcopy(old))
        with self.assertRaisesRegex(ValueError, "protocol"):
            protocol.require_compatible(old, self.metadata())
        with self.assertRaisesRegex(ValueError, "fresh output"):
            protocol.require_resume(old, self.metadata())
        old["recorder_sha256"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown legacy"):
            protocol.protocol_identity(old)

    def test_resume_accepts_matching_request_and_preserves_mismatched_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.json"
            prepared.write_text(json.dumps({"target_revision": TARGET_REVISION, "context_length": 3328}))
            destination = root / "eagle3"
            destination.mkdir()
            meta = self.metadata()
            meta["prepared_sha256"] = hashlib.sha256(prepared.read_bytes()).hexdigest()
            raw = json.dumps(meta).encode()
            (destination / "run.json").write_bytes(raw)
            settings = meta["server_settings"]
            args = types.SimpleNamespace(port=31000, serving_mode="optimized", max_concurrency=1,
                                         enable_prefix_cache=False, gpu_uuid="GPU-one", diagnostic_runtime=None)
            command = settings["command"]
            with mock.patch("trial_server.server_command", return_value=(command, {}, {})), \
                    mock.patch("trial_protocol.current_gpu_record", return_value=meta["gpu_record"]):
                sequence.require_matching_saved_run(destination, args, root, prepared)
                for key, value in (("serving_mode", "eager-debug"), ("max_concurrency", 4),
                                   ("enable_prefix_cache", True), ("gpu_uuid", "GPU-two")):
                    changed = copy.copy(args)
                    setattr(changed, key, value)
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, "fresh output"):
                        sequence.require_matching_saved_run(destination, changed, root, prepared)
                    self.assertEqual((destination / "run.json").read_bytes(), raw)
            self.assertEqual(list(destination.iterdir()), [destination / "run.json"])

    def test_diagnostic_resume_rejects_changed_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.json"
            prepared.write_text(json.dumps({"target_revision": TARGET_REVISION, "context_length": 3328}))
            destination = root / "eagle3"
            destination.mkdir()
            runtime = root / "diagnostic-runtime"
            package = runtime / "sglang"
            package.mkdir(parents=True)
            instrumentation = package / "diagnostic-instrumentation.json"
            instrumentation.write_text('{"test": true}')
            meta = self.metadata()
            meta["prepared_sha256"] = hashlib.sha256(prepared.read_bytes()).hexdigest()
            meta["server_settings"]["diagnostic"] = {
                "instrumentation_sha256": hashlib.sha256(instrumentation.read_bytes()).hexdigest(),
                "entrypoint_sha256": meta["measurement_protocol"]["source_sha256"]["trial_entrypoint.py"],
            }
            args = types.SimpleNamespace(port=31000, serving_mode="optimized", max_concurrency=1,
                                         enable_prefix_cache=False, gpu_uuid="GPU-one", diagnostic_runtime=runtime)
            with mock.patch("trial_server.server_command", return_value=(meta["server_settings"]["command"], {}, {})), \
                    mock.patch("trial_protocol.current_gpu_record", return_value=meta["gpu_record"]):
                (destination / "run.json").write_text(json.dumps(meta))
                sequence.require_matching_saved_run(destination, args, root, prepared)
                meta["server_settings"]["diagnostic"]["entrypoint_sha256"] = "changed"
                raw = json.dumps(meta).encode()
                (destination / "run.json").write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "entrypoint"):
                    sequence.require_matching_saved_run(destination, args, root, prepared)
                self.assertEqual((destination / "run.json").read_bytes(), raw)

    def test_resume_rejects_same_gpu_with_changed_driver(self):
        recorded = self.metadata()
        expected = copy.deepcopy(recorded)
        expected["gpu_record"] = "GPU-one, NVIDIA L40S, new-driver"
        with self.assertRaisesRegex(ValueError, "gpu_record"):
            protocol.require_resume(recorded, expected)

    def test_team_reuse_rejects_changed_checkpoint(self):
        meta = {**protocol_metadata("transformers-team"), "configuration": "team-ffn-75", "phase": "primary"}
        meta["server_settings"].update(checkpoint_sha256="old", training_data_sha256="data", draft_vocabulary_file_sha256="vocab")
        manifest = {"checkpoints": {"75": {"sha256": "new"}}, "training_data_sha256": "data", "vocabulary_sha256": "vocab"}
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            protocol.require_current_team(meta, "team-ffn-75", "primary", manifest)

    def test_team_reuse_distinguishes_vocabulary_file_and_token_list_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft_vocab.json"
            keep = [128001, 128009, 42, 17]
            path.write_text(json.dumps({"target_token_ids": keep, "source": "training-frequency"}, indent=2) + "\n")
            file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            ids_sha = hashlib.sha256(json.dumps(keep, separators=(",", ":")).encode()).hexdigest()
            self.assertNotEqual(file_sha, ids_sha)
            meta = {**protocol_metadata("transformers-team"), "configuration": "team-ffn-75", "phase": "primary"}
            meta["server_settings"].update(checkpoint_sha256="checkpoint", training_data_sha256="data",
                draft_vocabulary_sha256=ids_sha, draft_vocabulary_file_sha256=file_sha)
            manifest = {"checkpoints": {"75": {"sha256": "checkpoint"}},
                        "training_data_sha256": "data", "vocabulary_sha256": file_sha}
            protocol.require_current_team(meta, "team-ffn-75", "primary", manifest)
            meta["server_settings"]["draft_vocabulary_file_sha256"] = ids_sha
            with self.assertRaisesRegex(ValueError, "draft_vocabulary_file_sha256"):
                protocol.require_current_team(meta, "team-ffn-75", "primary", manifest)

    def test_team_pair_rejects_attention_and_runtime_changes(self):
        left = {**protocol_metadata("transformers-team"), "phase": "primary"}
        for key in protocol.TEAM_FIELDS:
            right = copy.deepcopy(left)
            right["server_settings"][key] = "changed"
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "serving settings"):
                protocol.require_compatible(left, right)


if __name__ == "__main__":
    unittest.main()
