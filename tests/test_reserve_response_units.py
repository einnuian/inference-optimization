import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools.build_reserve_response_units import predecessor, render, SHARED_SOURCES, TARGET
from tools.build_training_units import graph
from training.candidate_retention import sha_file
from training.cluster import run_reserve_responses as runner


class ResponseUnitTests(unittest.TestCase):
    def test_existing_queue_graph_supplies_each_expected_predecessor(self):
        root = Path("/cluster/training")
        rev = "a" * 40
        graph_by_id = {u["id"]: u for u in graph(root, rev)}
        for arm in ("b-a8", "b-a32", "b-a128", "qualification"):
            name = f"training-pilot-{arm}" if arm != "qualification" else "training-restart-b"
            doc = {**graph_by_id[name + "-" + rev[:8]], "source_commit": rev,
                   "cwd": str(root / "source-releases" / rev)}
            actual_arm, _, receipt, _, checkpoint = predecessor(root, doc)
            self.assertEqual(actual_arm, arm)
            law = "both" if arm == "qualification" else "greedy"
            case = runner.registered_case(root, root / "source-releases" / rev, arm, law)
            self.assertEqual(case.checkpoint, root / checkpoint)
            self.assertEqual(case.receipt, root / receipt)
            with self.assertRaisesRegex(ValueError, "producer"):
                predecessor(root, {**doc, "argv": ["python", "-m", "wrong"]})

    def test_rendered_laws_wait_for_exact_producer_and_paired_greedy(self):
        from tools.build_data_units import approved_ref
        root = Path("/cluster/training")
        revision, producer = "a" * 40, "b" * 40
        graph_by_id = {u["id"]: u for u in graph(root, producer)}
        hashes = {name: "c" * 64 for name in SHARED_SOURCES}
        doc = {**graph_by_id["training-pilot-b-a8-" + producer[:8]], "source_commit": producer,
               "cwd": str(root / "source-releases" / producer), "source_hashes": hashes}
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.check_output", return_value="commit"), \
                patch("tools.build_released_units.source_hashes", return_value=hashes), \
                patch("tools.build_released_units.worker_module", return_value=SimpleNamespace(verify=lambda unit: None)):
            dest = Path(tmp) / "candidates"
            greedy, stochastic = render(Path(tmp), root, revision, [doc], dest)
            self.assertEqual(greedy["requires_units"], [approved_ref(doc)])
            self.assertEqual(stochastic["requires_units"], [approved_ref(doc), approved_ref(greedy)])
            self.assertEqual(greedy["min_remaining_seconds"], 7200)
            self.assertEqual(stochastic["review_status"], "candidate")
            self.assertEqual(sorted(p.suffixes for p in dest.iterdir()), [[".candidate", ".json"]] * 2)
            self.assertEqual(render(Path(tmp), root, revision, [doc], dest), [greedy, stochastic])
            with self.assertRaisesRegex(ValueError, "disagree"):
                render(Path(tmp), root, revision, [{**doc, "source_hashes": {}}], dest)

    def test_terminal_pilot_validation_checks_signature_and_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = runner.registered_case(root, root, "b-a8", "greedy")
            case.receipt.parent.mkdir(parents=True)
            signature = case.receipt.parent / "run-signature.json"
            signature.write_text("{}")
            receipt = {"status": "passed", "arm": "b-a8", "teacher_revision": TARGET,
                       "source_commit": "b" * 40, "signature_sha256": sha_file(signature),
                       "optimizer": {"checkpoint_step": 28}, "checkpoint_sha256": "e" * 64}
            case.receipt.write_text(json.dumps(receipt))
            self.assertEqual(runner.identify_weights(case, "b-a8", "b" * 40), (28, "e" * 64))
            signature.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "signature"):
                runner.identify_weights(case, "b-a8", "b" * 40)

    def test_publication_is_complete_and_a_retry_validates_prior_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / "source-releases" / ("c" * 40)
            case = runner.registered_case(root, release, "qualification", "both")
            case.receipt.parent.mkdir(parents=True)
            case.receipt.write_text("{}")
            case.panel.parent.mkdir(parents=True)
            case.panel.write_text("{}")
            snapshot = {"model_id": "Qwen/Qwen3-8B", "revision": TARGET, "path": "/cache/" + TARGET,
                        "verified_sha256": {"weights": "d" * 64}}
            (root / "teacher-snapshot.json").write_text(json.dumps(snapshot))
            (root / "teacher-acquisition.json").write_text(json.dumps({"status": "passed", "revision": TARGET,
                "snapshot": snapshot["path"], "verified_files": 1}))

            def measured(args):
                args.out.mkdir()
                (args.out / "responses.jsonl").write_text("{}\n")
                (args.out / "conditional-drift.json").write_text("{}")
                run = {"target_revision": TARGET, "target_snapshot_sha256": sha_file(args.teacher_snapshot),
                       "update": 2, "training_purpose": "qualification", "panel_sha256": sha_file(args.panel),
                       "panel_size": 2, "decode": case.modes, "gpu_count": 1, "max_new_tokens": 32,
                       "repeats": 1, "checkpoint_sha256": "e" * 64, "gpu_uuid": "fixture"}
                totals = {m: {"qwen": {"requests": 2}, "reserve": {"requests": 2}} for m in case.modes}
                summary = {"greedy_mismatches": [], "greedy_pairs": 2, "totals": totals,
                           "responses_sha256": sha_file(args.out / "responses.jsonl"),
                           "conditional_drift_sha256": sha_file(args.out / "conditional-drift.json")}
                (args.out / "summary.json").write_text(json.dumps(summary))
                (args.out / "run.json").write_text(json.dumps(run))

            with patch.object(runner, "identify_weights", return_value=(2, None)), \
                    patch.object(runner, "allocation"), patch.object(runner, "measure", side_effect=measured) as mock_run:
                runner.publish(root, release, "qualification", "both", "b"*40)
                runner.publish(root, release, "qualification", "both", "b"*40)
                self.assertEqual(mock_run.call_count, 1)
                folder = root / "measurements/reserve-responses" / release.name / "qualification/both"
                (folder / "responses.jsonl").write_text("changed")
                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    runner.publish(root, release, "qualification", "both", "b"*40)

    def test_qualification_uses_durable_restart_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = runner.registered_case(root, root, "qualification", "both")
            case.receipt.parent.mkdir(parents=True)
            state = {"checkpoint_step": 2, "sampled_weight_sha256": "a" * 64}
            receipt = {"status": "passed", "identity": {"method": "b", "stage": "restart", "teacher_revision": TARGET},
                       "result": {"state": state}}
            case.receipt.write_text(json.dumps(receipt))
            with patch.object(runner, "check_state", return_value=state):
                self.assertEqual(runner.identify_weights(case, "qualification", "b" * 40), (2, None))
            with patch.object(runner, "check_state", return_value={**state, "sampled_weight_sha256": "c" * 64}):
                with self.assertRaisesRegex(ValueError, "optimizer state"):
                    runner.identify_weights(case, "qualification", "b" * 40)
