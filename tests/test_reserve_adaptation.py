"""Check additive checkpoint transfer and supervision on causally shifted clean banks."""
from dataclasses import replace
import copy
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.refresh_warmup import distill_turn, promotion_example, promotion_loss
from training.reserve_b import ReserveB
from training.candidate_retention import sha_file
from training.reserve_continuation import optimizer_parameters, restore_parent
from training.reserve_teacher import QwenBranchTeacher
from training.reserve_rollout import train_cycle
from test_reserve_b import Target, small


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.old = small()
        self.config = replace(self.old, prefix_residual="conditioned", prefix_residual_width=8)
        self.target = Target(self.config)
        self.teacher = QwenBranchTeacher(self.target, self.config)
        self.row = {"id": "turn", "prompt_ids": [1, 3], "completion_ids": list(range(2, 20))}

    def test_cold_residual_preserves_adam_history_through_frozen_window(self):
        parent = ReserveB(self.old)
        parent_opt = torch.optim.AdamW(parent.parameters(), lr=.002, betas=(.9, .95), fused=True)
        # Distinct moments make an accidental parameter permutation observable.
        for i, parameter in enumerate(parent.parameters(), 1):
            parameter.grad = torch.full_like(parameter, i / 100.)
        parent_opt.step()
        parent_opt.zero_grad(set_to_none=True)
        child = ReserveB(self.config)
        opt = torch.optim.AdamW(optimizer_parameters(child, .004), lr=.002, betas=(.9, .95), fused=True)
        restore_parent(child, opt, {"model": parent.state_dict(),
                                    "optimizer": copy.deepcopy(parent_opt.state_dict())}, True)
        self.assertTrue(all(p not in opt.state for p in child.head.prefix_residual.parameters()))
        self.assertEqual([group["lr"] for group in opt.param_groups], [.002, .004])
        child.requires_grad_(False)
        child.head.prefix_residual.requires_grad_(True)
        _, work, _ = distill_turn(child, self.teacher, self.row, seed=7, cursor=0, anchors=1,
                                  temperature=1., eos=[], stop=[False], head_only=True,
                                  windows=[(0, [2]), (1, [3, 4, 5])])
        self.assertEqual(work["supervised_prediction_rows"], 2)
        self.assertEqual(work["prefix_residual_vocab_rows"], 2)
        self.assertGreater(child.head.prefix_residual.output.weight.grad.abs().sum().item(), 0)
        opt.step()
        for parameter in child.head.prefix_residual.parameters():
            state = opt.state[parameter]
            self.assertEqual(state["step"].device, parameter.device)
            self.assertEqual(state["step"].dtype, torch.float32)
            self.assertEqual(float(state["step"]), 1.)
        self.assertTrue(all(p.grad is None for name, p in child.named_parameters()
                            if not name.startswith("head.prefix_residual.")))
        opt.zero_grad(set_to_none=True)
        child.requires_grad_(True)
        shared = dict(child.named_parameters())
        for name, p in parent.named_parameters():
            self.assertTrue(torch.equal(shared[name], p))
            p.grad = torch.ones_like(p)
            shared[name].grad = torch.ones_like(p)
        parent_opt.step()
        opt.step()
        for name, p in parent.named_parameters():
            self.assertTrue(torch.equal(shared[name], p), name)

    def test_promoted_bank_is_independent_of_unobserved_future_and_receives_gradient(self):
        model = ReserveB(self.config)
        example = promotion_example(self.row, self.config, 2, 4, [], 7, sample=False)
        ids, anchor, jump, width = example
        banks = []
        def capture(_model, _args, output):
            bank = output[0]
            bank.retain_grad()
            banks.append(bank)
        with model.register_forward_hook(capture):
            loss, matches = promotion_loss(model, self.teacher, example, 1.)
            loss.backward()
            self.assertEqual(len(matches), width)
            self.assertGreater(banks[0].grad[self.config.active:].abs().sum().item(), 0.)
            changed = ids[:anchor + jump + 1] + [(v + 1) % self.config.vocab for v in ids[anchor + jump + 1:]]
            promotion_loss(model, self.teacher, (changed, anchor, jump, width), 1.)
        self.assertTrue(torch.equal(banks[0], banks[2]))
        self.assertTrue(torch.equal(banks[1], banks[3]))
        matched = promotion_example(self.row, replace(self.config, states=7), 2, 4, [], 7, sample=False)
        self.assertEqual(example, matched)
        self.assertIsNone(promotion_example({**self.row, "completion_ids": [2, 3, 4]},
                                            self.config, 2, 4, [3], 7, sample=False))

    def test_rollout_counts_only_executed_residual_projections(self):
        model = ReserveB(self.config)
        calls = []
        with model.head.prefix_residual.output.register_forward_hook(lambda *unused: calls.append(1)):
            result = train_cycle(model, self.teacher, self.row["prompt_ids"], max_new_tokens=4,
                                 generator=torch.Generator().manual_seed(8), mode="greedy")
        self.assertGreater(len(calls), 0)
        self.assertEqual(result.work["prefix_residual_vocab_rows"], len(calls))
        self.assertEqual(result.work["full_correction_vocab_rows"], 0)

    def test_scratch_recipe_selects_the_registered_batch_and_objective(self):
        from training.train_reserve import arguments
        argv = ["train", "--teacher-snapshot", "qwen", "--rows", "rows", "--run-dir", "tmp",
                "--warmup-steps", "0", "--joint-steps", "64", "--curriculum", "mixed_a"]
        with patch("sys.argv", argv):
            args = arguments()
        self.assertEqual((args.accumulation, args.lr, args.refresh_anchors), (64, 3e-4, 8))
        self.assertEqual((args.prefix_residual, args.joint_loss), ("conditioned", "all_proposed"))
        self.assertIsNone(args.fork_from)

    def test_changed_batch_requires_an_explicit_additive_head_stage(self):
        from test_reserve_training_corrections import ContinuationTests
        fixture = ContinuationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        child = copy.deepcopy(fixture.current)
        child.update(accumulation=64, residual_lr=3e-4, head_only_steps=64, joint_steps=64)
        child["config"].update(prefix_residual="conditioned", prefix_residual_width=8)
        child["source_sha256"]["reserve_b.py"] = "reviewed-head"
        allowed = fixture.allowed + ["reserve_b.py"]
        _, provenance = fixture.inspect(signature=child, allowed=allowed)
        self.assertTrue(provenance["added_prefix_residual"])
        self.assertEqual(provenance["adaptation_settings"]["parent_effective_batch"], 512)
        self.assertEqual(provenance["data_cursor_start"], 72 * 512)
        child["head_only_steps"] = 0
        with self.assertRaisesRegex(ValueError, "accumulation"):
            fixture.inspect(signature=child, allowed=allowed)

    def test_scratch_and_stage_b_share_only_the_explicit_training_history(self):
        import training.train_reserve as trainer

        row = self.row
        cfg = self.config
        class Rows:
            def __init__(self, path, *args, **kwargs):
                self.sha256 = Path(path).name
                self.groups = {self.sha256}
                self.training_indices = range(64)
            def __len__(self):
                return 64
            def __getitem__(self, cursor):
                return {**row, "id": str(cursor)}
            row_for = __getitem__
            def anchor(self, cursor):
                return row["prompt_ids"], str(cursor), 0
            def close(self):
                pass

        class Clock:
            def __init__(self, *args):
                pass
            def finish(self):
                return {"training_step_wall_seconds": 1.}

        class CpuTorch:
            cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                                   device_count=lambda: 1,
                                   get_device_name=lambda *_: "H100 CPU fixture",
                                   max_memory_allocated=lambda: 0, synchronize=lambda *_: None)
            optim = SimpleNamespace(AdamW=lambda params, **kw:
                torch.optim.AdamW(params, **{k: v for k, v in kw.items() if k != "fused"}))
            device = staticmethod(lambda *_: torch.device("cpu"))
            def __getattr__(self, name):
                return getattr(torch, name)

        with tempfile.TemporaryDirectory() as temp, ExitStack() as st:
            root = Path(temp)
            revision = "a" * 40
            snapshot = root / "teacher.json"
            snapshot.write_text(json.dumps({"model_id": "Qwen/Qwen3-8B", "path": f"/snapshot/{revision}",
                                            "revision": revision}))
            self.target.generation_config = SimpleNamespace(eos_token_id=[])
            st.enter_context(patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=self.target))
            st.enter_context(redirect_stdout(io.StringIO()))
            for name, value in {"torch": CpuTorch(), "StepClock": Clock, "TrainingRows": Rows,
                                "RegeneratedRows": Rows, "ReserveConfig": lambda **kw: cfg,
                                "EligibleTrainingTurns": lambda r: SimpleNamespace(indices=range(64), receipt={}),
                                "checked_manifest": lambda *a: {"rung": "local"}}.items():
                st.enter_context(patch.object(trainer, name, value))
            for stage, local_steps, global_step in (("mixed_a", 3, 3), ("mixed_b", 1, 4)):
                run = root / stage
                run.mkdir()
                argv = ["train", "--purpose", "study", "--curriculum", stage, "--teacher-snapshot", str(snapshot),
                        "--rows", "train", "--validation-rows", "heldout", "--validation-prompts", "1",
                        "--run-dir", str(run), "--warmup-steps", "0", "--joint-steps", str(local_steps),
                        "--refresh-anchors", "2", "--max-new-tokens", "3"]
                if stage == "mixed_a":
                    with patch("sys.argv", argv + ["--stop-after-steps", "2"]):
                        self.assertEqual(trainer.train(trainer.arguments(), [False]), 0)
                    preflight = torch.load(run / "checkpoint.pt", weights_only=True)
                    self.assertEqual(preflight["completed_steps"], 2)
                    self.assertFalse(preflight["study_candidates"]["candidates"])
                    self.assertFalse(json.loads((run / "study-candidates.json").read_text())["study_complete"])
                    argv.append("--resume")
                else:
                    old = root / "mixed_a" / "checkpoint.pt"
                    argv.extend(["--fork-from", str(old), "--fork-sha256", sha_file(old)])
                with patch("sys.argv", argv):
                    args = trainer.arguments()
                self.assertEqual(trainer.train(args, [False]), 0)
                records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in records], list(range(1, local_steps + 1)))
                self.assertEqual([r["step"] for r in records if "selection" in r], [local_steps])
                metrics = records[-1]
                self.assertEqual(metrics["global_step"], global_step)
                self.assertEqual(metrics["data_cursor_start"], (global_step - 1) * 64)
                self.assertEqual(metrics["learning_rate"], 3e-4 * global_step / 16)
                terms = metrics["objective_terms"]["sources"]
                self.assertEqual(terms["authentic"]["turns"], 16 if stage == "mixed_a" else 32)
                self.assertEqual(terms["promotion"]["turns"], 16)
                self.assertGreater(terms["promotion"]["rows"], 0)
                self.assertIn(1, map(int, metrics["selection"]["fixed_clean_by_slot"]))
                self.assertIn("greedy", metrics["selection"]["rollout_by_decode_and_slot"])
                ckpt = torch.load(run / "checkpoint.pt", weights_only=True)
                self.assertEqual("continuation" in ckpt["signature"], stage == "mixed_b")
