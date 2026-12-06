"""Check full-prompt first-token release, cache alignment and authenticated old weights."""
import ast
from dataclasses import asdict
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_reserve_b import small
from test_reserve_responses import CachedTarget, TwoTokenDraft, TwoTokenTeacher
from test_response_ttft import Clock
from training import reserve_b, reserve_rollout, reserve_teacher, reserve_response as response
from training.candidate_retention import sha_file
from training.measure_reserve_responses import load_drafter, source_compatibility, summary_totals
from training.reserve_b import ReserveB
from training.reserve_teacher import QwenBranchTeacher


def options(cap=15, *, mode="greedy", temperature=1., eos=()):
    return dict(cap=cap, mode=mode, temperature=temperature, eos=frozenset(eos),
                generator=torch.Generator().manual_seed(42))


class NoDraft:
    def __call__(self, *args):
        raise AssertionError("A terminal first token must finish before drafting")


class DirectFirstTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.c = small()
        self.target = CachedTarget(self.c).eval()

    def test_cap_one_and_first_eos_release_without_drafting(self):
        self.target.head.weight.data.zero_()
        for prompt in ([7], [4, 7, 5]):
            for cap, eos in ((1, ()), (4, (0,))):
                with self.subTest(prompt=prompt, cap=cap, eos=eos):
                    teacher = QwenBranchTeacher(self.target, self.c)
                    out = response.reserve_response(NoDraft(), teacher, prompt, first_token_mode="direct",
                                                    **options(cap, eos=eos))
                    self.assertEqual(out["completion_ids"], [0])
                    self.assertEqual(out["rounds"], [])
                    self.assertEqual(out["initial_target_tokens"], 1)
                    self.assertEqual(out["first_token_mode"], "direct")
                    self.assertEqual(out["stop_reason"], "eos" if eos else "cap")
                    self.assertIsNone(teacher.cache)
                    self.assertIsNone(teacher.last_clean)
                    self.assertFalse(teacher.pending)

    def test_direct_first_token_clock_precedes_any_draft_work(self):
        clock = Clock()
        class Teacher:
            device = torch.device("cpu")
            def begin_full_prompt(self, prompt):
                clock.advance(5)
                return torch.tensor([1., 0.]), len(prompt)
            def finish(self):
                clock.advance(13)
        def draw(*args):
            clock.advance(1)
            return 0
        with patch.object(response, "_clock", clock), patch.object(response, "draw", draw):
            out = response.reserve_response(NoDraft(), Teacher(), [1], first_token_mode="direct", **options(1))
        self.assertEqual(out["ttft_seconds"], 6.)
        self.assertEqual(out["prefill_seconds"], 5.)
        self.assertEqual(out["request_seconds"], 19.)
        self.assertEqual(len(clock.reads), 4)

    def test_direct_token_is_outside_speculative_rounds_and_cache_is_aligned(self):
        class CheckedDraft(ReserveB):
            def __init__(self, config):
                super().__init__(config)
                self.seen = []
            def forward(self, teacher, anchor, position, phase, history=None):
                self.seen.append((position, phase))
                assert teacher.anchor_position == position
                assert teacher.native(2, None)[0].shape[-2] == position
                return super().forward(teacher, anchor, position, phase, history)
        model = CheckedDraft(self.c).eval()
        teacher = QwenBranchTeacher(self.target, self.c)
        out = response.reserve_response(model, teacher, [4, 7, 5], first_token_mode="direct", **options())
        reference = response.qwen_response(self.target, [4, 7, 5], **options())
        self.assertEqual(out["completion_ids"], reference["completion_ids"])
        self.assertEqual(model.seen[0], (3, 0))
        self.assertEqual(sum(row["committed"] for row in out["rounds"]) + 1, out["committed_tokens"])
        self.assertEqual(out["initial_target_tokens"], 1)
        self.assertTrue(any(phase == 3 for _, phase in model.seen))
        totals = summary_totals([{**out, "mode": "greedy", "arm": "reserve"}], 1)
        self.assertEqual(totals["greedy"]["reserve"]["initial_target_tokens"], 1)

    def test_stochastic_first_draw_uses_target_temperature_and_same_seed(self):
        for temperature in (.5, 2.):
            for prompt in ([7], [4, 7, 5]):
                with self.subTest(temperature=temperature, prompt=prompt):
                    target_options = options(1, mode="stochastic", temperature=temperature)
                    draft_options = options(1, mode="stochastic", temperature=temperature)
                    ordinary = response.qwen_response(self.target, prompt, **target_options)
                    direct = response.reserve_response(NoDraft(), QwenBranchTeacher(self.target, self.c), prompt,
                                                       first_token_mode="direct", **draft_options)
                    self.assertEqual(direct["completion_ids"], ordinary["completion_ids"])
                    self.assertTrue(torch.equal(target_options["generator"].get_state(),
                                                draft_options["generator"].get_state()))

    def test_stochastic_direct_then_verification_preserves_toy_joint_law(self):
        class Teacher(TwoTokenTeacher):
            def begin_full_prompt(self, prompt):
                return self.logits[prompt[-1]], len(prompt)
        teacher, draft = Teacher(), TwoTokenDraft()
        opts = options(2, mode="stochastic", temperature=2.)
        counts = torch.zeros(2, 2)
        for _ in range(3500):
            ids = response.reserve_response(draft, teacher, [0], first_token_mode="direct", **opts)["completion_ids"]
            counts[ids[0], ids[1]] += 1
        torch.testing.assert_close(counts / counts.sum(), torch.tensor([[.04, .16], [.56, .24]]), rtol=0, atol=.025)

    def test_drafting_failure_releases_full_prompt_cache(self):
        teacher = QwenBranchTeacher(self.target, self.c)
        with self.assertRaisesRegex(AssertionError, "finish before drafting"):
            response.reserve_response(NoDraft(), teacher, [4, 7, 5], first_token_mode="direct", **options(2))
        self.assertIsNone(teacher.cache)
        self.assertFalse(teacher.pending)

    def test_default_keeps_speculative_first_policy(self):
        model = ReserveB(self.c).eval()
        out = response.reserve_response(model, QwenBranchTeacher(self.target, self.c), [4, 7, 5], **options(2))
        self.assertEqual(out["first_token_mode"], "speculative")
        self.assertEqual(out["initial_target_tokens"], 0)
        self.assertEqual(sum(row["committed"] for row in out["rounds"]), out["committed_tokens"])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_real_qwen_full_prefill_logits_cache_and_first_token_in_both_precisions(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        c = self.c
        for dtype in (torch.float32, torch.bfloat16):
            target = Qwen3ForCausalLM(Qwen3Config(hidden_size=c.target_width, intermediate_size=32,
                num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                vocab_size=c.vocab, max_position_embeddings=128)).to(dtype).eval().requires_grad_(False)
            for prompt in ([7], [4, 7, 5]):
                with self.subTest(dtype=dtype, prompt=prompt), torch.inference_mode():
                    features = []
                    def capture(module, inputs, output):
                        states = output[0] if isinstance(output, tuple) else output
                        features.append(states[0, -1].clone())
                    handles = [layer.register_forward_hook(capture) for layer in target.model.layers[-c.taps:]]
                    try:
                        reference = target(input_ids=torch.tensor([prompt]), use_cache=True,
                                           logits_to_keep=1, return_dict=True)
                    finally:
                        for handle in handles:
                            handle.remove()
                    teacher = QwenBranchTeacher(target, c)
                    logits, position = teacher.begin_full_prompt(prompt)
                    self.assertEqual(position, len(prompt))
                    self.assertEqual(teacher.cache.get_seq_length(), len(prompt))
                    torch.testing.assert_close(logits, reference.logits[0, -1].float(), atol=0, rtol=0)
                    torch.testing.assert_close(teacher.last_clean, torch.stack(features), atol=0, rtol=0)
                    for layer in range(5):
                        ours = teacher.native(layer, None)
                        expected = reference.past_key_values.layers[layer]
                        torch.testing.assert_close(ours[0], expected.keys, atol=0, rtol=0)
                        torch.testing.assert_close(ours[1], expected.values, atol=0, rtol=0)
                    teacher.finish()
                    direct = response.reserve_response(NoDraft(), teacher, prompt,
                                                       first_token_mode="direct", **options(1))
                    self.assertEqual(direct["completion_ids"], [int(logits.argmax())])
            # Later BF16 serial/block parity remains a separate numerical investigation.
            model = ReserveB(c).to(dtype).eval()
            direct = response.reserve_response(model, QwenBranchTeacher(target, c), [4, 7, 5],
                                               first_token_mode="direct", **options(12))
            self.assertEqual(sum(row["committed"] for row in direct["rounds"]) + 1, 12)
            if dtype == torch.float32:
                ordinary = response.qwen_response(target, [4, 7, 5], **options(12))
                self.assertEqual(direct["completion_ids"], ordinary["completion_ids"])


class SourceCompatibilityTests(unittest.TestCase):
    def sources(self, folder):
        old = folder / "old/training"
        current = folder / "current"
        old.mkdir(parents=True)
        current.mkdir()
        originals = {
            "reserve_b.py": "class ReserveB:\n    pass\n",
            "reserve_teacher.py": "class QwenBranchTeacher:\n    def begin(self, prompt):\n        return prompt\n",
            "reserve_rollout.py": "import torch\ndef helper():\n    return 1\ndef verify():\n    return helper()\ndef train_cycle():\n    return 1\n"}
        changed = dict(originals)
        changed["reserve_teacher.py"] += "    def begin_full_prompt(self, prompt):\n        return prompt\n"
        changed["reserve_rollout.py"] = originals["reserve_rollout.py"].replace("def train_cycle():\n    return 1", "def train_cycle():\n    return 2")
        for name in originals:
            (old / name).write_text(originals[name])
            (current / name).write_text(changed[name])
        return old.parent, {name: sha_file(old / name) for name in originals}, {name: current / name for name in originals}

    def test_historical_mode_authenticates_all_old_files_and_records_both_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            release, expected, sources = self.sources(Path(tmp))
            with self.assertRaisesRegex(ValueError, "source differs"):
                source_compatibility(expected, sources)
            hashes, evidence = source_compatibility(expected, sources, release)
            self.assertEqual(set(evidence["permitted_differences"]), {"reserve_teacher.py", "reserve_rollout.py"})
            self.assertEqual(evidence["inference_source_sha256"], hashes)
            self.assertEqual(evidence["checkpoint_source_sha256"], expected)
            (release / "training/reserve_b.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "checkpoint source hashes"):
                source_compatibility(expected, sources, release)

    def test_verifier_helper_import_and_old_adapter_changes_are_rejected(self):
        mutations = [("reserve_rollout.py", "return helper()", "return 0"),
                     ("reserve_rollout.py", "def helper():\n    return 1", "def helper():\n    return 2"),
                     ("reserve_rollout.py", "import torch", "import math"),
                     ("reserve_teacher.py", "def begin(self, prompt):\n        return prompt", "def begin(self, prompt):\n        return []"),
                     ("reserve_b.py", "pass", "changed = True")]
        for filename, old_text, new_text in mutations:
            with self.subTest(filename=filename, old_text=old_text), tempfile.TemporaryDirectory() as tmp:
                release, expected, sources = self.sources(Path(tmp))
                path = sources[filename]
                path.write_text(path.read_text().replace(old_text, new_text))
                with self.assertRaises(ValueError):
                    source_compatibility(expected, sources, release)

    def test_old_checkpoint_loads_only_with_authenticated_compatible_sources(self):
        cfg = small()
        original_teacher = ast.parse(Path(reserve_teacher.__file__).read_text())
        klass = next(node for node in original_teacher.body if isinstance(node, ast.ClassDef))
        klass.body = [node for node in klass.body if not isinstance(node, ast.FunctionDef) or node.name != "begin_full_prompt"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "release/training"
            source.mkdir(parents=True)
            (source / "reserve_teacher.py").write_text(ast.unparse(original_teacher))
            for module in (reserve_b, reserve_rollout):
                (source / Path(module.__file__).name).write_text(Path(module.__file__).read_text())
            runtime = {"torch": "fixture", "transformers": "fixture"}
            signature = dict(config=asdict(cfg), teacher_revision="a"*40, runtime=runtime, temperature=1.,
                source_sha256={path.name: sha_file(path) for path in source.iterdir()})
            checkpoint = root / "candidate.pt"
            torch.save(dict(step=72, model=ReserveB(cfg).state_dict(), signature=signature), checkpoint)
            with self.assertRaisesRegex(ValueError, "source differs"):
                load_drafter(checkpoint, "a"*40, runtime, torch.device("cpu"))
            model, identity = load_drafter(checkpoint, "a"*40, runtime, torch.device("cpu"),
                                           training_source_release=source.parent)
            self.assertEqual(identity["update"], 72)
            self.assertEqual(identity["inference_source_compatibility"]["mode"], "authenticated_training_release")
            self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
