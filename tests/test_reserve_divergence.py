"""Check divergence selection and cache-isolated counterfactual replay on a tiny causal target."""
import copy
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from test_reserve_b import small
from test_reserve_responses import CachedTarget, PlannedDraft
from training import diagnose_reserve_divergence as diagnostic
from training.diagnose_reserve_divergence import (
    CaptureTeacher, cache_difference, emitted_kind, from_same_cache,
    load_original_response, project_fp32, recorded_first_token_options, replay_environment, replay_qwen_evidence,
    select_pair, top_two, same_rounds)
from training.reserve_b import ReserveB
from training.reserve_response import qwen_response, reserve_response
from training import sampling_correction
from training.candidate_retention import sha_file


def options(cap=10):
    return dict(cap=cap, mode="greedy", temperature=1., eos=frozenset(),
                generator=torch.Generator().manual_seed(42))


class DivergenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = small()
        self.target = CachedTarget(self.config).eval().requires_grad_(False)
        self.prompt = [4, 7, 5]

    def test_selects_earliest_recorded_mismatch_and_supports_specific_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "responses.jsonl"
            rows = []
            for name, ids in (("later", [1, 2, 9]), ("earlier", [1, 9, 3])):
                for arm, completion in (("qwen", [1, 2, 3]), ("reserve", ids)):
                    rows.append(dict(id=name, arm=arm, repeat=0, mode="greedy", seed=1,
                                     prompt_ids=[4, 5], completion_ids=completion))
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(select_pair(path)[:2], ("earlier", 1))
            self.assertEqual(select_pair(path, "later")[:2], ("later", 2))
            rows[-1]["prompt_ids"] = [5]
            path.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "different inputs"):
                select_pair(path)

    def test_block_and_serial_reuse_identical_cache_without_mutating_it(self):
        initial = self.target(input_ids=torch.tensor([self.prompt]), use_cache=True,
                              logits_to_keep=1, return_dict=True).past_key_values
        saved = copy.deepcopy(initial)
        block = from_same_cache(self.target, [1, 2, 3], initial, serial=False)
        serial = from_same_cache(self.target, [1, 2, 3], initial, serial=True)
        torch.testing.assert_close(block["native"], serial["native"])
        torch.testing.assert_close(block["fp32_head"], serial["fp32_head"])
        diff = cache_difference(initial, saved)
        for layer in diff["layers"]:
            self.assertEqual(layer["keys"]["max_abs_difference"], 0.)
            self.assertEqual(layer["values"]["max_abs_difference"], 0.)
        fresh = from_same_cache(self.target, self.prompt, None, serial=False, last_only=True)
        self.assertEqual(fresh["native"].shape, (1, self.config.vocab))

    def test_future_token_control_checks_only_the_selected_row(self):
        tokens = [1, 2, 3]
        cache = self.target(input_ids=torch.tensor([self.prompt]), use_cache=True,
                            logits_to_keep=1, return_dict=True).past_key_values
        block = from_same_cache(self.target, tokens, cache, serial=False)
        report = {"status": "traced", "comparisons": {"same_cache_block_vs_serial": {"argmax_equal": False}}}
        diagnostic.record_future_token_control(report, self.target, tokens, 1, cache, block)
        self.assertEqual(report["status"], "traced")
        self.assertEqual(report["future_token_control"], {
            "status": "passed", "verifier_row": 1, "input_ids": [1, 2, 4], "changed_tokens": 1,
            "hidden_max_abs_difference": 0., "logits": {"argmax_equal": True, "max_abs_difference": 0.}})
        with patch.object(diagnostic, "from_same_cache") as replay:
            diagnostic.record_future_token_control(report, self.target, tokens, 2, cache, block)
        replay.assert_not_called()
        self.assertEqual(report["status"], "traced")
        self.assertEqual(report["future_token_control"], {
            "status": "untested_no_future_tokens", "changed_tokens": 0, "verifier_row": 2})

    def test_changed_or_nonfinite_control_row_blocks_training_even_if_the_winner_is_unchanged(self):
        block = {"native": torch.tensor([[0., 2.], [0., 4.]]), "hidden": torch.zeros(2, 2)}
        for field, value, status, winner_equal in (
            ("hidden", 0.25, "potential_future_token_dependency", True),
            ("native", 1., "potential_future_token_dependency", True),
            ("native", 3., "potential_future_token_dependency", False),
            ("native", float("inf"), "nonfinite_future_token_control", False),
            ("hidden", float("nan"), "nonfinite_future_token_control", True),
        ):
            with self.subTest(field=field, value=value):
                perturbed = {name: states.clone() for name, states in block.items()}
                perturbed[field][0, 0] = value
                report = {"status": "traced"}
                with patch.object(diagnostic, "from_same_cache", return_value=perturbed) as replay:
                    diagnostic.record_future_token_control(report, self.target, [1, 2], 0, None, block)
                replay.assert_called_once_with(self.target, [1, 3], None, serial=False)
                self.assertEqual(report["status"], status)
                control = report["future_token_control"]
                self.assertEqual(control["status"], status)
                self.assertEqual(control["logits"]["argmax_equal"], winner_equal)
                self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_fp32_projection_keeps_stored_weights_and_reports_margin(self):
        states = torch.randn(2, self.config.target_width)
        expected = self.target.head(states)
        torch.testing.assert_close(project_fp32(self.target, states, chunk=7), expected)
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium")
            project_fp32(self.target, states, chunk=7)
            self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        finally:
            torch.set_float32_matmul_precision(previous)
        self.assertEqual(top_two(torch.tensor([1., 3., 2.])),
                         {"argmax_id": 1, "top_ids": [1, 2], "top_logits": [3., 2.], "top_tie_count": 1, "top_margin": 1.})

    def test_ties_and_round_reproduction_are_explicit(self):
        result = top_two(torch.tensor([2., 2., 2., 1.]))
        self.assertEqual(result["argmax_id"], 0)
        self.assertEqual(result["top_ids"], [0, 1])
        self.assertEqual(result["top_tie_count"], 3)
        row = dict(round=1, accepted=0, reached=1, proposed=7, committed=1, corrections=1, bonuses=0)
        self.assertTrue(same_rounds([row], [dict(row)]))
        self.assertFalse(same_rounds([row], [dict(row, proposed=6)]))

    def test_capture_and_ordinary_replay_preserve_generation_and_cache_position(self):
        self.target.head.weight.data.zero_()
        model = ReserveB(self.config).eval()
        teacher = CaptureTeacher(self.target, self.config, len(self.prompt), output_index=4)
        observed = reserve_response(model, teacher, self.prompt, **options())
        reference = qwen_response(self.target, self.prompt, **options())
        self.assertEqual(observed["completion_ids"], reference["completion_ids"])
        point = teacher.captured
        located = emitted_kind(observed["rounds"], 4)
        self.assertEqual(located["output_offset"], point["output_offset"])
        ordinary = replay_qwen_evidence(self.target, qwen_response, self.prompt, options(), 4,
                                        point["anchor_position"])
        self.assertEqual(ordinary["response"]["completion_ids"], reference["completion_ids"])
        self.assertEqual(ordinary["cache"].layers[0].keys.shape[-2], point["anchor_position"])
        # A mismatch in the first output uses a cache cropped to the prompt's last-token anchor.
        first = replay_qwen_evidence(self.target, qwen_response, self.prompt, options(), 0, len(self.prompt)-1)
        self.assertEqual(first["cache"].layers[0].keys.shape[-2], len(self.prompt)-1)

    def test_emitted_origin_distinguishes_acceptance_correction_and_bonus(self):
        rows = [dict(round=1, committed=3, accepted=2, corrections=1, bonuses=0),
                dict(round=2, committed=3, accepted=2, corrections=0, bonuses=1)]
        self.assertEqual(emitted_kind(rows, 1)["token_origin"], "accepted")
        self.assertEqual(emitted_kind(rows, 2)["token_origin"], "correction")
        self.assertEqual(emitted_kind(rows, 5)["token_origin"], "bonus")
        self.assertEqual(emitted_kind(rows, 5)["verifier_row"], 2)

    def test_direct_first_replay_locates_the_first_correction_after_prefill(self):
        self.target.head.weight.data.zero_()
        identity = {"first_token_policy": {"qwen": "direct", "reserve": "direct"}}
        record = {"first_token_mode": "direct", "initial_target_tokens": 1}
        teacher = CaptureTeacher(self.target, self.config, len(self.prompt), output_index=1)
        observed = reserve_response(PlannedDraft([[1, 2, 3]]), teacher, self.prompt,
                                    **recorded_first_token_options(identity, record), **options(cap=2))
        self.assertEqual(observed["completion_ids"], [0, 0])
        self.assertEqual(observed["initial_target_tokens"], 1)
        point = teacher.captured
        located = emitted_kind(observed["rounds"], 1, initial_target_tokens=observed["initial_target_tokens"])
        self.assertEqual((located["output_offset"], located["verifier_row"], located["token_origin"]),
                         (1, 0, "correction"))
        self.assertEqual(point["output_offset"], located["output_offset"])
        self.assertEqual(point["before"].layers[0].keys.shape[-2], len(self.prompt))
        self.assertEqual(point["anchor"], observed["completion_ids"][0])
        with self.assertRaisesRegex(ValueError, "direct first token"):
            emitted_kind(observed["rounds"], 0, initial_target_tokens=1)

    def test_recorded_policy_preserves_legacy_calls_and_rejects_inconsistent_metadata(self):
        self.assertEqual(recorded_first_token_options({}, {}), {})
        record = {"first_token_mode": "speculative", "initial_target_tokens": 0}
        identity = {"first_token_policy": {"reserve": "speculative"}}
        self.assertEqual(recorded_first_token_options(identity, record), {"first_token_mode": "speculative"})
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            recorded_first_token_options(identity, dict(record, first_token_mode="direct"))
        with self.assertRaisesRegex(ValueError, "Initial target count"):
            recorded_first_token_options(identity, dict(record, initial_target_tokens=1))

    def test_runner_passes_recorded_mode_to_both_replays_and_stops_on_changed_capture(self):
        # Exercise the run-level argument routing and failure gate using recorded response stand-ins.
        common = dict(id="prompt", repeat=0, mode="greedy", seed=42, prompt_ids=self.prompt)
        qwen = dict(common, arm="qwen", completion_ids=[0, 0])
        row = dict(round=1, accepted=0, reached=1, proposed=1, committed=1, corrections=1, bonuses=0)
        reserve = dict(common, arm="reserve", completion_ids=[0, 1], rounds=[row],
                       first_token_mode="direct", initial_target_tokens=1)
        def saved_response(draft, teacher, prompt, **kwargs):
            if isinstance(teacher, CaptureTeacher):
                teacher.captured = {"fixture": True}
                return dict(reserve, rounds=[dict(row, accepted=1)])
            return reserve

        replay = Mock(side_effect=saved_response)
        original = SimpleNamespace(qwen_response=Mock(return_value=qwen), reserve_response=replay)
        report = self.run_cpu_replay(qwen, reserve, original)
        self.assertEqual(report["status"], "instrumented_replay_changed")
        self.assertTrue(report["reserve_rounds_reproduce_record"])
        self.assertFalse(report["traced_reserve_rounds_reproduce_replay"])
        self.assertEqual([call.kwargs["first_token_mode"] for call in replay.call_args_list], ["direct", "direct"])
        self.assertTrue(all(not call.kwargs.get("profile", False) for call in replay.call_args_list))
        self.assertIs(type(replay.call_args_list[0].args[1]), diagnostic.QwenBranchTeacher)
        self.assertIs(type(replay.call_args_list[1].args[1]), CaptureTeacher)

    def run_cpu_replay(self, qwen, reserve, original):
        loader = Mock()
        loader.from_pretrained.return_value = self.target
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as folder, ExitStack() as mocks:
            path = Path(folder)
            args = SimpleNamespace(responses=path/"responses.jsonl", run=path/"run.json", original_source=path,
                                   teacher_snapshot=path/"teacher.json", prompt_id=None, repeat=0, out=path/"out.json")
            args.responses.write_text(json.dumps(qwen) + "\n" + json.dumps(reserve))
            args.teacher_snapshot.write_text(json.dumps({"revision": "v", "path": folder}))
            args.run.write_text(json.dumps(dict(runtime={"torch": "test", "transformers": "test"}, target_revision="v",
                target_snapshot_sha256="fixture", checkpoint=folder, checkpoint_sha256="fixture", target_dtype="bfloat16",
                attention="sdpa", gpu_model="test", first_token_policy={"reserve": "direct"}, phase_profile=True,
                max_new_tokens=2, temperature=1.0, eos=[])))
            mocks.enter_context(patch.dict("sys.modules", {"transformers": SimpleNamespace(AutoModelForCausalLM=loader)}))
            for function, value in (("sha_file", "fixture"), ("version", "test"), ("replay_environment", {}),
                                    ("load_original_response", original),
                                    ("load_drafter", (ReserveB(self.config), {"update": 1}))):
                mocks.enter_context(patch.object(diagnostic, function, return_value=value))
            for method, value in (("device_count", 1), ("is_bf16_supported", True), ("get_device_name", "test")):
                mocks.enter_context(patch.object(torch.cuda, method, return_value=value))
            mocks.enter_context(patch.object(torch, "device", return_value=cpu))
            diagnostic.run(args)
            return json.loads(args.out.read_text())

    def test_runner_gates_future_token_dependence_independently_of_serial_block_drift(self):
        self.target.head.weight.data.zero_()
        def scripted_response(model, teacher, prompt, **kwargs):
            return reserve_response(PlannedDraft([[1]]), teacher, prompt, **kwargs)
        original = SimpleNamespace(qwen_response=qwen_response, reserve_response=scripted_response)
        common = dict(id="prompt", repeat=0, mode="greedy", seed=42, prompt_ids=self.prompt)
        for use_future in (False, True):
            # Both block heads select token 1. Only the second head reads a later hidden row.
            def block_head(module, args, output):
                if output.ndim == 2 and len(output) > 1:
                    output[0, 1] = 10. + args[0][-1, 0] if use_future else 10.
            with self.subTest(use_future=use_future), self.target.head.register_forward_hook(block_head):
                qwen = qwen_response(self.target, self.prompt, **options(cap=2))
                teacher = diagnostic.QwenBranchTeacher(self.target, self.config)
                reserve = scripted_response(None, teacher, self.prompt, first_token_mode="direct", **options(cap=2))
                report = self.run_cpu_replay(dict(common, arm="qwen", **qwen), dict(common, arm="reserve", **reserve), original)
                self.assertFalse(report["comparisons"]["same_cache_block_vs_serial"]["argmax_equal"])
                control = report["future_token_control"]
                self.assertTrue(control["logits"]["argmax_equal"])
                self.assertEqual(control["status"], "potential_future_token_dependency" if use_future else "passed")
                self.assertEqual(report["status"], "potential_future_token_dependency" if use_future else "traced")

    @patch("training.diagnose_reserve_divergence.device_uuid", return_value="device-b")
    @patch.dict("os.environ", {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0"})
    def test_replay_validates_effective_math_and_reports_physical_device(self, _uuid):
        legacy = replay_environment({})
        self.assertIsNone(legacy["same_gpu_uuid"])
        self.assertIsNone(legacy["recorded_matmul"])
        recorded = legacy["replay_matmul"]
        identity = {"gpu_uuid": "device-b", "target_output_heads": {"matmul": recorded}}
        self.assertTrue(replay_environment(identity)["same_gpu_uuid"])
        different = replay_environment(dict(identity, gpu_uuid="device-a"))
        self.assertEqual((different["original_gpu_uuid"], different["gpu_uuid"], different["same_gpu_uuid"]),
                         ("device-a", "device-b", False))
        for key, changed in (("effective_precision", "different"),
                             ("effective_allow_tf32", not recorded["effective_allow_tf32"]),
                             ("cublas_tf32_override", None)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                replay_environment({"target_output_heads": {"matmul": dict(recorded, **{key: changed})}})
        with self.assertRaisesRegex(ValueError, "missing cublas_tf32_override"):
            replay_environment({"target_output_heads": {"matmul": {k: v for k, v in recorded.items()
                                                                  if k != "cublas_tf32_override"}}})
        with patch.dict("os.environ", {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}):
            with self.assertRaisesRegex(ValueError, "FP32 counterfactual"):
                replay_environment({})

    def test_original_response_loader_requires_recorded_source_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            (source / "training").mkdir()
            path = source / "training/reserve_response.py"
            path.write_text("value = 42\n")
            identity = {"benchmark_source_sha256": {"reserve_response.py": sha_file(path),
                        "sampling_correction.py": sha_file(Path(sampling_correction.__file__))}}
            self.assertEqual(load_original_response(source, identity).value, 42)
            path.write_text("value = 43\n")
            with self.assertRaisesRegex(ValueError, "source differs"):
                load_original_response(source, identity)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_transformer_cache_clone_supports_serial_and_block_replay(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        c = self.config
        target = Qwen3ForCausalLM(Qwen3Config(hidden_size=c.target_width, intermediate_size=32,
            num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            vocab_size=c.vocab, max_position_embeddings=128)).eval().requires_grad_(False)
        before = target(input_ids=torch.tensor([self.prompt]), use_cache=True,
                        logits_to_keep=1, return_dict=True).past_key_values
        block = from_same_cache(target, [1, 2], before, serial=False)
        serial = from_same_cache(target, [1, 2], before, serial=True)
        torch.testing.assert_close(block["native"], serial["native"], atol=1e-5, rtol=1e-5)
        self.assertEqual(before.get_seq_length(), len(self.prompt))


if __name__ == "__main__":
    unittest.main()
