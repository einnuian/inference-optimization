"""Exercise full-response boundaries, committed KV, both decode laws and timing aggregation."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from test_reserve_b import Target, small
from training import reserve_b, reserve_rollout, reserve_teacher
from training.candidate_retention import sha_file
from training.measure_reserve_responses import load_drafter, load_panel, seed_for, summary_totals
from training.reserve_b import ReserveB, draw
from training.reserve_response import qwen_response, reserve_response
from training.reserve_teacher import QwenBranchTeacher


class CachedTarget(Target):
    def forward(self, input_ids, use_cache, logits_to_keep, return_dict, past_key_values=None):
        states = self.model(input_ids=input_ids, past_key_values=past_key_values)
        return SimpleNamespace(logits=self.head(states.last_hidden_state[:, -logits_to_keep:]),
                               past_key_values=states.past_key_values)


class PlannedDraft:
    """Emit scripted proposals to force specific branches in the ordinary target adapter."""
    def __init__(self, scripts):
        self.c = SimpleNamespace(active=3)
        self.scripts = iter(scripts)
        self.head = self
        self.starts = []

    def __call__(self, teacher, anchor, position, step, history):
        if torch.is_grad_enabled() or (history is None) != (step == 0):
            raise AssertionError("Round history or gradient mode changed")
        if teacher.anchor_position != position or teacher.native(2, None)[0].shape[-2] != position:
            raise AssertionError("The target cache ends at the wrong position")
        self.starts.append((step, position))
        return torch.zeros(3, 1), torch.arange(position + 1, position + 4)

    def propose(self, rows, anchor, mode, generator, eos):
        ids = next(self.scripts)[:len(rows)]
        if eos:
            for j, token in enumerate(ids):
                if token in eos:
                    ids = ids[:j + 1]
                    break
        return torch.tensor(ids), torch.zeros(len(ids), 25)


class TwoTokenTeacher:
    """Use a Markov target whose row depends on the last committed or proposed token."""
    def __init__(self):
        self.device = torch.device("cpu")
        self.logits = 2 * torch.tensor([[.2, .8], [.7, .3]]).log()

    def begin(self, prompt):
        return prompt[-1], len(prompt) - 1

    def verify(self, anchor, ids):
        return self.logits[[anchor] + ids.tolist()]

    def commit(self, accepted, rejected):
        return None

    def finish(self):
        pass


class TwoTokenDraft:
    def __init__(self):
        self.c = SimpleNamespace(active=1)
        self.head = self
        self.logits = torch.tensor([[.85, .15]]).log()

    def __call__(self, teacher, anchor, position, step, history):
        return self.logits, torch.tensor([position + 1])

    def propose(self, rows, anchor, mode, generator, eos):
        return torch.tensor([draw(rows[0], mode, generator)]), rows


class ResponseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = small()
        self.target = CachedTarget(self.config).eval()
        self.teacher = QwenBranchTeacher(self.target, self.config)
        self.prompt = [4, 7, 5]

    def options(self, cap, eos=(), mode="greedy"):
        return dict(cap=cap, mode=mode, temperature=1., eos=frozenset(eos),
                    generator=torch.Generator().manual_seed(42))

    def test_multicycle_partial_rejection_bonus_and_cap(self):
        self.target.head.weight.data.zero_()  # All conditional argmax IDs are zero.
        draft = PlannedDraft([[0, 1, 1], [0, 0, 0], [1, 1, 1], [0, 1, 1], [0, 0, 0]])
        result = reserve_response(draft, self.teacher, self.prompt, **self.options(11), profile=True)
        self.assertEqual(result["completion_ids"], [0] * 11)
        self.assertEqual(draft.starts, [(0, 2), (1, 4), (2, 8), (3, 9), (0, 11)])
        self.assertEqual([(r["accepted"], r["corrections"], r["bonuses"]) for r in result["rounds"]],
                         [(1, 1, 0), (3, 0, 1), (0, 1, 0), (1, 1, 0), (2, 0, 0)])
        self.assertEqual(len(self.target.model.calls), 1 + len(draft.starts))
        self.assertEqual(result["stop_reason"], "cap")
        self.assertIsNone(self.teacher.cache)
        self.assertTrue(all(r[k] >= 0 for r in result["rounds"]
                            for k in ("draft_seconds", "verification_seconds", "state_seconds")))

    def test_eos_accepted_or_corrected_or_bonus(self):
        self.target.head.weight.data.zero_()
        for script, expected in [([0, 1, 2], (1, 0)), ([2, 0, 1], (0, 1))]:
            result = reserve_response(PlannedDraft([script]), self.teacher, self.prompt, **self.options(5, {0}))
            self.assertEqual(result["stop_reason"], "eos")
            self.assertEqual(result["completion_ids"], [0])
            r = result["rounds"][0]
            self.assertEqual((r["accepted"], r["corrections"]), expected)
        # A deterministic Markov target alternates 0 -> 1 -> 0, so the accepted 1 yields an EOS bonus.
        teacher = TwoTokenTeacher()
        draft = TwoTokenDraft()
        draft.logits = torch.tensor([[0., 1.]])
        result = reserve_response(draft, teacher, [0], **self.options(5, {0}))
        self.assertEqual(result["completion_ids"], [1, 0])
        self.assertEqual(result["rounds"][0]["bonuses"], 1)
        self.assertEqual(result["stop_reason"], "eos")

    def test_actual_drafter_against_cached_and_full_prefix_target(self):
        model = ReserveB(self.config).eval()
        for prompt in ([7], self.prompt):
            result = reserve_response(model, self.teacher, prompt, **self.options(15))
            reference = qwen_response(self.target, prompt, **self.options(15))
            independent = list(prompt)
            for _ in range(15):
                row = self.target(input_ids=torch.tensor([independent]), use_cache=True, logits_to_keep=1,
                                  return_dict=True)
                independent.append(int(row.logits[0, -1].argmax()))
            self.assertEqual(reference["completion_ids"], independent[len(prompt):])
            self.assertEqual(result["completion_ids"], reference["completion_ids"])
            self.assertGreater(len(result["rounds"]), 4)
            self.assertEqual(sum(r["committed"] for r in result["rounds"]), result["committed_tokens"])

    def test_stochastic_joint_law_at_temperature_two(self):
        teacher, draft = TwoTokenTeacher(), TwoTokenDraft()
        opts = self.options(2, mode="stochastic")
        opts["temperature"] = 2.
        counts = torch.zeros(2, 2)
        for _ in range(3500):
            ids = reserve_response(draft, teacher, [0], **opts)["completion_ids"]
            counts[ids[0], ids[1]] += 1
        torch.testing.assert_close(counts / counts.sum(), torch.tensor([[.04, .16], [.56, .24]]), rtol=0, atol=.025)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_transformers_qwen_greedy_multicycle(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        cfg = self.config
        target = Qwen3ForCausalLM(Qwen3Config(hidden_size=cfg.target_width, intermediate_size=32,
            num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            vocab_size=cfg.vocab, max_position_embeddings=128)).eval()
        model = ReserveB(cfg).eval()
        expected = target.generate(input_ids=torch.tensor([self.prompt]), do_sample=False, eos_token_id=None,
                                   pad_token_id=0, max_new_tokens=16)[0, len(self.prompt):].tolist()
        actual = reserve_response(model, QwenBranchTeacher(target, cfg), self.prompt, **self.options(16))
        self.assertEqual(actual["completion_ids"], expected)
        self.assertEqual(qwen_response(target, self.prompt, **self.options(16))["completion_ids"], expected)

    def test_checkpoint_restore_uses_signed_source_and_frozen_bfloat16_weights(self):
        cfg = asdict(self.config)
        model = ReserveB(self.config)
        modules = [Path(m.__file__) for m in (reserve_b, reserve_rollout, reserve_teacher)]
        runtime = {"torch": "fixture", "transformers": "fixture"}
        signature = {"config": cfg, "teacher_revision": "a" * 40, "runtime": runtime, "temperature": .8,
                     "source_sha256": {path.name: sha_file(path) for path in modules}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step-1.pt"
            torch.save({"model": model.state_dict(), "step": 1, "config": cfg, "signature": signature}, path)
            restored, identity = load_drafter(path, "a" * 40, runtime, torch.device("cpu"))
            self.assertEqual(identity["update"], 1)
            self.assertEqual(identity["training_temperature"], .8)
            self.assertFalse(restored.training)
            for trained, inferred in zip(model.parameters(), restored.parameters()):
                self.assertFalse(inferred.requires_grad)
                torch.testing.assert_close(trained.to(torch.bfloat16), inferred, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "revision"):
                load_drafter(path, "b" * 40, runtime, torch.device("cpu"))

    def test_panel_seed_and_token_weighted_totals(self):
        class Tokenizer:
            def apply_chat_template(self, msgs, **kw):
                self.kw = kw
                return [1, 2]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "panel.jsonl"
            path.write_text(json.dumps({"id": "a", "messages": [{"role": "user", "content": "example"}]}))
            tokenizer = Tokenizer()
            self.assertEqual(load_panel(path, tokenizer, 2, 4), [("a", None, [1, 2])])
            self.assertEqual(tokenizer.kw, dict(tokenize=True, return_dict=False, add_generation_prompt=True,
                                                enable_thinking=False))
            with self.assertRaises(ValueError):
                load_panel(path, tokenizer, 2, 3)
        self.assertNotEqual(seed_for(42, 0, "a", "stochastic"), seed_for(42, 1, "a", "stochastic"))
        rows = [dict(mode="greedy", arm="reserve", committed_tokens=n, prefill_seconds=.5,
                     decode_seconds=t-.5, request_seconds=t) for n, t in [(2, 1.), (10, 3.)]]
        totals = summary_totals(rows, 1)["greedy"]["reserve"]
        self.assertEqual(totals["tokens_per_request_second"], 3.)
        self.assertEqual(totals["gpu_seconds"], 4.)
