"""Check branch-aligned supervision and reproducible model/Adam continuation."""
import copy
from contextlib import ExitStack, nullcontext, redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from training.candidate_retention import sha_file
from training.reserve_b import ReserveB, ReserveConfig
from training.reserve_continuation import COMPATIBLE_FIELDS, inspect_parent, next_cursor, training_cursor
from training.reserve_rollout import train_cycle
from training.reserve_teacher import QwenBranchTeacher
from training.train_reserve import arguments, validate


torch.set_num_threads(1)


def small_config():
    return ReserveConfig(width=24, ffn=48, target_width=32, n_query=4, n_kv=2, head_dim=8,
                         vocab=63, rank=16, summary=4, shortlist=5, taps=3, window=3,
                         active=3, states=3, refresh_layers=(0, 1, 2, 3, 4), recurrent_layer=2)


class FixedHead(nn.Module):
    def __init__(self, ids, vocab):
        super().__init__()
        scores = torch.full((len(ids), vocab), -2.)
        scores[torch.arange(len(ids)), ids] = 2.
        self.scores = nn.Parameter(scores)

    def propose(self, rows, anchor, mode, generator, eos):
        scores = self.scores[:len(rows)]
        ids = scores.detach().argmax(-1)
        for j, value in enumerate(ids.tolist()):
            if value in eos:
                ids, scores = ids[:j + 1], scores[:j + 1]
                break
        return ids, scores


class FixedDraft(nn.Module):
    def __init__(self, config, ids):
        super().__init__()
        self.c = config
        self.head = FixedHead(ids, config.vocab)

    def forward(self, teacher, anchor, position, phase, history):
        return torch.zeros(self.c.active, self.c.width), torch.arange(position + 1, position + 1 + self.c.active)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(42)
        self.c = small_config()
        self.target = Qwen3ForCausalLM(Qwen3Config(hidden_size=32, intermediate_size=64,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            vocab_size=63, max_position_embeddings=128)).eval().requires_grad_(False)
        # Find a reproducible first acceptance followed by an EOS correction.
        for token in range(1, 63):
            prompt = [1, 17, 3, token]
            a = int(self.target(torch.tensor([prompt])).logits[0, -1].argmax())
            correction = int(self.target(torch.tensor([prompt + [a]])).logits[0, -1].argmax())
            if a != correction:
                break
        self.prompt, self.a, self.correction = prompt, a, correction
        other = [i for i in range(63) if i not in {a, correction}]
        self.ids = [a, other[0], other[1]]

    def run_cycle(self, coverage="reached", *, eos=None, cap=7):
        model = FixedDraft(self.c, self.ids)
        teacher = QwenBranchTeacher(self.target, self.c)
        labels, prefixes = [], []
        def record(prefix, logits):
            prefixes.append(list(prefix))
            labels.append(logits.clone())
            return logits
        cycle = train_cycle(model, teacher, self.prompt, generator=torch.Generator().manual_seed(1),
                            eos={self.correction} if eos is None else eos, max_new_tokens=cap,
                            joint_loss=coverage, target_logits_fn=record)
        return model, teacher, cycle, labels, prefixes

    def test_all_proposed_teaches_suffix_on_the_actual_branch(self):
        old, _, reached, _, _ = self.run_cycle()
        new, teacher, dense, labels, prefixes = self.run_cycle("all_proposed")
        self.assertEqual(reached.emitted, [self.a, self.correction])
        self.assertEqual(dense.emitted, reached.emitted)
        self.assertEqual(reached.reached, [2])
        self.assertEqual((reached.loss_rows, dense.loss_rows), (2, 3))
        self.assertEqual(prefixes, [self.prompt + self.ids[:j] for j in range(4)])
        for prefix, logits in zip(prefixes, labels):
            independent = self.target(torch.tensor([prefix])).logits[0, -1]
            torch.testing.assert_close(logits, independent, atol=1e-6, rtol=1e-5)
        p = torch.stack(labels[:3]).softmax(-1)
        expected = (p * (p.log() - new.head.scores.log_softmax(-1))).sum() / 3
        torch.testing.assert_close(dense.loss, expected)
        reached.loss.backward()
        dense.loss.backward()
        self.assertEqual(float(old.head.scores.grad[2].abs().sum()), 0.)
        self.assertGreater(float(new.head.scores.grad[2].abs().sum()), 0.)
        self.assertEqual(dense.work["teacher_backbone_calls"], reached.work["teacher_backbone_calls"])
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))
        self.assertIsNone(teacher.cache)

    def test_eos_width_cap_and_bonus_are_respected(self):
        _, _, eos_cycle, labels, _ = self.run_cycle("all_proposed", eos={self.a})
        self.assertEqual(eos_cycle.loss_rows, 1)
        self.assertEqual(len(labels), 2)  # One proposal and one excluded bonus distribution.
        _, _, capped, labels, _ = self.run_cycle("all_proposed", eos=set(), cap=1)
        self.assertEqual((capped.loss_rows, len(capped.emitted), len(labels)), (1, 1, 2))

    def test_next_round_uses_the_committed_correction(self):
        _, _, cycle, _, prefixes = self.run_cycle("all_proposed", eos=set(), cap=4)
        self.assertEqual(prefixes[4], self.prompt + cycle.emitted[:2])
        self.assertEqual(prefixes[4], self.prompt + [self.a, self.correction])
        self.assertEqual(cycle.loss_rows, cycle.work["proposed_tokens"])

    def test_validation_retains_reached_loss_for_both_training_objectives(self):
        from types import SimpleNamespace
        settings = SimpleNamespace(seed=3, validation_prompts=1, decode="greedy", temperature=1.,
                                   max_new_tokens=7, joint_loss="all_proposed")
        row = {"prompt_ids": self.prompt, "completion_ids": [self.a], "id": "heldout"}
        model = FixedDraft(self.c, self.ids)
        teacher = QwenBranchTeacher(self.target.to(torch.bfloat16), self.c)
        result = validate(model, teacher, [row], settings, [self.correction], torch.device("cpu"), [False])
        self.assertEqual(result["loss_coverage"], "reached")
        self.assertEqual(result["loss_rows"], 2)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent_dir = self.root / "parent"
        self.parent_dir.mkdir()
        self.path = self.parent_dir / "checkpoint.pt"
        self.model = ReserveB(small_config())
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=5e-5, betas=(.9, .95), weight_decay=.01)
        self.update(self.model, self.opt)
        self.old = {key: "same" for key in COMPATIBLE_FIELDS}
        self.old.update(purpose="study", config=asdict(small_config()), warmup_steps=36, joint_steps=36,
                        joint_cursor_start_step=None, accumulation=512, lr=5e-5, weight_decay=.01,
                        source_sha256={"train_reserve.py": "old", "reserve_b.py": "model", "reserve_rollout.py": "rollout"})
        self.current = copy.deepcopy(self.old)
        self.current.update(warmup_steps=0, joint_steps=36, joint_loss="all_proposed")
        self.current["source_sha256"].update({"train_reserve.py": "new", "reserve_continuation.py": "added"})
        self.allowed = ["train_reserve.py", "reserve_continuation.py"]
        self.record = {"signature": self.old, "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                       "completed_steps": 72, "pending_validation": None}
        self.save()

    def save(self):
        torch.save(self.record, self.path)
        self.sha = sha_file(self.path)

    @staticmethod
    def update(model, opt):
        opt.zero_grad()
        sum(p.square().mean() for p in model.parameters()).backward()
        opt.step()

    def inspect(self, **kwargs):
        return inspect_parent(kwargs.get("path", self.path), kwargs.get("sha", self.sha),
                              kwargs.get("signature", self.current), kwargs.get("allowed", self.allowed),
                              kwargs.get("run_dir", self.root / "new"))

    def test_restores_model_and_adam_and_preserves_next_update(self):
        record, provenance = self.inspect()
        copy_model = ReserveB(small_config())
        copy_opt = torch.optim.AdamW(copy_model.parameters(), lr=5e-5, betas=(.9, .95), weight_decay=.01)
        copy_model.load_state_dict(record["model"])
        copy_opt.load_state_dict(record["optimizer"])
        self.update(self.model, self.opt)
        self.update(copy_model, copy_opt)
        for a, b in zip(self.model.parameters(), copy_model.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(provenance["data_cursor_start"], 72 * 512)
        self.assertEqual(provenance["parent_global_steps"], 72)
        self.assertEqual(sha_file(self.path), self.sha)
        self.assertEqual(provenance["source_changes"]["reserve_continuation.py"]["parent"], None)

    def test_cursor_follows_parent_mapping_and_nested_continuation(self):
        self.old["joint_cursor_start_step"] = 0
        self.assertEqual(next_cursor(self.old, 72), 36 * 512)
        self.old["continuation"] = {"data_cursor_start": 10000}
        self.assertEqual(next_cursor(self.old, 9), 10000 + 9 * 512)
        self.assertEqual(training_cursor(self.old, 9, 4), 10000 + 9 * 512 + 4)

    def test_rejects_unlisted_sources_and_immutable_identity_changes(self):
        with self.assertRaisesRegex(ValueError, "Declare exactly"):
            self.inspect(allowed=["train_reserve.py"])
        for key in COMPATIBLE_FIELDS:
            changed = copy.deepcopy(self.current)
            changed[key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "parent|study"):
                self.inspect(signature=changed)
        changed = copy.deepcopy(self.current)
        changed["source_sha256"]["reserve_b.py"] = "changed"
        with self.assertRaisesRegex(ValueError, "drafter implementation"):
            self.inspect(signature=changed, allowed=self.allowed + ["reserve_b.py"])

    def test_rejects_wrong_hash_parent_directory_and_incomplete_optimizer(self):
        with self.assertRaisesRegex(ValueError, "fork-sha256"):
            self.inspect(sha="a" * 64)
        with self.assertRaisesRegex(ValueError, "separate output"):
            self.inspect(run_dir=self.parent_dir)
        self.record["optimizer"]["state"] = {}
        self.save()
        with self.assertRaisesRegex(ValueError, "initialized AdamW"):
            self.inspect()

    def test_cli_uses_explicit_local_schedule_and_preserves_default_objective(self):
        base = ["train", "--teacher-snapshot", "teacher.json", "--rows", "train.jsonl", "--run-dir", "new",
                "--warmup-steps", "0", "--joint-steps", "36"]
        with patch.object(sys, "argv", base):
            self.assertEqual(arguments().joint_loss, "reached")
        child = base + ["--purpose", "study", "--validation-rows", "val.jsonl", "--fork-from", str(self.path),
                        "--fork-sha256", self.sha, "--joint-loss", "all_proposed", "--checkpoint-step", "9",
                        "--checkpoint-step", "18", "--checkpoint-step", "36"]
        with patch.object(sys, "argv", child):
            parsed = arguments()
        self.assertEqual(parsed.checkpoint_step, [9, 18, 36])
        self.assertEqual(parsed.fork_from, self.path)


class TrainerContinuationIntegrationTests(unittest.TestCase):
    """Exercise actual save, fork, candidate and resume orchestration on CPU."""
    def test_fork_resume_replays_exact_weights_and_preserves_parent(self):
        import training.train_reserve as trainer

        class Rows:
            def __init__(self, path, *args, **kwargs):
                self.path = Path(path)
                self.sha256 = self.path.name
                self.groups = {self.path.name}
                self.training_indices = range(4)
            def __len__(self):
                return 4
            def __getitem__(self, index):
                return {"id": str(index), "prompt_ids": [1, 2], "completion_ids": [3, 4]}
            def anchor(self, cursor):
                return [1, 2, cursor % 4], str(cursor % 4), 1
            def close(self):
                pass

        class Clock:
            def __init__(self, *args):
                pass
            def finish(self):
                return {"training_step_wall_seconds": 1.0}
            def cancel(self):
                pass

        class CpuTorch:
            cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda *args: "NVIDIA H100 (CPU orchestration fixture)",
                synchronize=lambda *args: None, max_memory_allocated=lambda: 0)
            device = staticmethod(lambda *args: torch.device("cpu"))
            autocast = staticmethod(lambda *args, **kwargs: nullcontext())
            optim = SimpleNamespace(AdamW=lambda params, **kwargs:
                torch.optim.AdamW(params, **{k: v for k, v in kwargs.items() if k != "fused"}))
            def __getattr__(self, name):
                return getattr(torch, name)

        cursors = []
        def cycle(model, teacher, prompt, **kwargs):
            if torch.is_grad_enabled():
                cursors.append((kwargs["generator"].initial_seed(), kwargs["joint_loss"]))
            loss = sum(p.square().mean() for p in model.parameters())
            return SimpleNamespace(loss=loss, loss_rows=1, work={"supervised_prediction_rows": 1},
                                   widths=[3], accepted=[0], reached=[1], queries=[3], emitted=[1])

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            revision = "a" * 40
            snapshot = root / "teacher.json"
            snapshot.write_text(json.dumps({"model_id": "Qwen/Qwen3-8B", "revision": revision,
                                            "path": f"/teacher/{revision}"}))
            target = SimpleNamespace(to=lambda device: target, generation_config=SimpleNamespace(eos_token_id=[]))
            for name, value in {
                "torch": CpuTorch(), "TrainingRows": Rows, "RegeneratedRows": Rows,
                "EligibleTrainingTurns": lambda rows: SimpleNamespace(indices=range(4), receipt={"eligible_turns": 4}),
                "checked_manifest": lambda *args: {"manifest_sha256": "fixture", "rung": "local"},
                "ReserveConfig": lambda **kwargs: small_config(),
                "QwenBranchTeacher": lambda *args: SimpleNamespace(), "StepClock": Clock,
                "train_cycle": cycle,
            }.items():
                stack.enter_context(patch.object(trainer, name, value))
            stack.enter_context(patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=target))
            stack.enter_context(redirect_stdout(io.StringIO()))

            def args_for(name, extra=()):
                run = root / name
                run.mkdir(exist_ok=True)
                argv = ["train", "--purpose", "study", "--teacher-snapshot", str(snapshot),
                        "--rows", str(root / "train.jsonl"), "--validation-rows", str(root / "val.jsonl"),
                        "--validation-prompts", "1", "--run-dir", str(run), "--warmup-steps", "0",
                        "--joint-steps", "2", "--checkpoint-step", "1", "--checkpoint-step", "2"]
                with patch.object(sys, "argv", argv + list(extra)):
                    return arguments()

            parent_args = args_for("parent")
            self.assertEqual(trainer.train(parent_args, [False]), 0)
            parent_path = parent_args.run_dir / "checkpoint.pt"
            parent_sha = sha_file(parent_path)
            parent = torch.load(parent_path, weights_only=True)
            common = ["--fork-from", str(parent_path), "--fork-sha256", parent_sha,
                      "--joint-loss", "all_proposed"]
            child_args = args_for("resumed", common + ["--stop-after-steps", "1"])
            cursors.clear()
            self.assertEqual(trainer.train(child_args, [False]), 0)
            self.assertEqual(cursors, [(44, "all_proposed")])
            init = torch.load(child_args.run_dir / "initialization.pt", weights_only=True)
            self.assertEqual((init["kind"], init["step"], init["global_step"]), ("checkpoint_fork_initialization", 0, 2))
            for name, value in parent["model"].items():
                torch.testing.assert_close(value, init["model"][name], atol=0, rtol=0)
            child_args = args_for("resumed", common + ["--resume"])
            self.assertEqual(trainer.train(child_args, [False]), 0)
            self.assertEqual(cursors, [(44, "all_proposed"), (45, "all_proposed")])
            resumed = torch.load(child_args.run_dir / "checkpoint.pt", weights_only=True)
            self.assertEqual((resumed["completed_steps"], resumed["global_completed_steps"]), (2, 4))
            registry = json.loads((child_args.run_dir / "study-candidates.json").read_text())
            self.assertEqual(set(registry["candidates"]), {"1", "2"})
            self.assertTrue(registry["study_complete"])
            uninterrupted = args_for("uninterrupted", common)
            self.assertEqual(trainer.train(uninterrupted, [False]), 0)
            final = torch.load(uninterrupted.run_dir / "checkpoint.pt", weights_only=True)
            for name, value in final["model"].items():
                torch.testing.assert_close(value, resumed["model"][name], atol=0, rtol=0)
            self.assertEqual(sha_file(parent_path), parent_sha)
            child_args.joint_loss = "reached"
            with self.assertRaisesRegex(ValueError, "identical recorded training signature"):
                trainer.train(child_args, [False])


if __name__ == "__main__":
    unittest.main()
