"""Audit block verification against independent prefixes in a native CPU Qwen3 model."""
import importlib.util
import unittest

import torch

from training.reserve_b import ReserveB, ReserveConfig
from training.reserve_response import qwen_response, reserve_response
from training.reserve_teacher import QwenBranchTeacher


class ScriptedProposals(torch.nn.Module):
    """Supply chosen branch tokens so the native target takes specific verification paths."""

    def __init__(self, scripts, vocab):
        super().__init__()
        self.scripts = iter(scripts)
        self.vocab = vocab

    def propose(self, rows, anchor, mode, generator, eos):
        tokens = next(self.scripts)[:len(rows)]
        for index, token in enumerate(tokens):
            if token in eos:
                tokens = tokens[:index + 1]
                break
        if len(tokens) != len(rows) and tokens[-1] not in eos:
            raise AssertionError("A proposal block can end early only at EOS")
        ids = torch.tensor(tokens)
        logits = torch.full((len(ids), self.vocab), -torch.inf)
        logits.scatter_(1, ids[:, None], 0.)
        return ids, logits


def options(cap, eos=()):
    return dict(cap=cap, mode="greedy", temperature=1., eos=frozenset(eos), generator=None)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
class VerifierInvariantTests(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        self.c = ReserveConfig(width=16, ffn=32, target_width=32, n_query=4, n_kv=2, head_dim=8,
                               vocab=53, rank=8, summary=4, shortlist=4, active=3, states=5,
                               taps=3, window=2, refresh_layers=(0, 2), recurrent_layer=1)
        config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             vocab_size=self.c.vocab, max_position_embeddings=128)
        config._attn_implementation = "sdpa"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            self.target = Qwen3ForCausalLM(config).eval().requires_grad_(False)
            self.draft = ReserveB(self.c).eval()
        self.prompt = [4, 12, 19, 2]

    def reference(self, ids):
        # Qwen exposes a normalized final hidden state. Its norm input is the last raw layer tap.
        last_layer = []
        with self.target.model.norm.register_forward_pre_hook(
                lambda module, args: last_layer.append(args[0][0].clone())):
            output = self.target(input_ids=torch.tensor([ids]), use_cache=True, output_hidden_states=True)
        taps = torch.stack([state[0] for state in output.hidden_states[1:-1]] + last_layer)
        return output, taps

    def assert_committed_prefix(self, teacher, prefix):
        self.assertEqual(teacher.anchor_position, len(prefix))
        if not prefix:
            self.assertIsNone(teacher.cache)
            self.assertIsNone(teacher.last_clean)
            return
        reference, taps = self.reference(prefix)
        torch.testing.assert_close(teacher.last_clean, taps[:, -1], atol=1e-6, rtol=1e-5)
        self.assertEqual(teacher.cache.get_seq_length(), len(prefix))
        for layer, (expected_k, expected_v) in enumerate(reference.past_key_values):
            for window in (None, self.c.window):
                start = 0 if window is None else max(0, len(prefix) - window)
                k, v = teacher.native(layer, window)
                torch.testing.assert_close(k, expected_k[:, :, start:], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(v, expected_v[:, :, start:], atol=1e-6, rtol=1e-5)

    def test_rejected_suffix_changes_only_its_causal_features(self):
        for prompt in ([4], self.prompt):
            for accepted in (0, 1, 2):
                with self.subTest(prompt=prompt, accepted=accepted):
                    seen = []
                    for suffix in ([9, 10, 11], [22, 23, 24]):
                        teacher = QwenBranchTeacher(self.target, self.c)
                        anchor, position = teacher.begin(prompt)
                        self.assertEqual((anchor, position), (prompt[-1], len(prompt) - 1))
                        self.assert_committed_prefix(teacher, prompt[:-1])
                        proposals = [5, 6][:accepted] + suffix[:3 - accepted]
                        scores = teacher.verify(anchor, torch.tensor(proposals))
                        reference, taps = self.reference(prompt + proposals)
                        torch.testing.assert_close(scores, reference.logits[0, position:], atol=1e-6, rtol=1e-5)
                        self.assertEqual(teacher.cache.get_seq_length(), len(prompt) + len(proposals))
                        with self.assertRaisesRegex(RuntimeError, "cropped"):
                            teacher.native(0, None)
                        rejected = teacher.commit(accepted, True)
                        self.assert_committed_prefix(teacher, prompt + proposals[:accepted])
                        torch.testing.assert_close(rejected, taps[:, len(prompt) + accepted:], atol=1e-6, rtol=1e-5)
                        seen.append((scores, teacher.last_clean, rejected))
                        teacher.finish()
                    left, right = seen
                    torch.testing.assert_close(left[0][:accepted + 1], right[0][:accepted + 1], atol=0, rtol=0)
                    torch.testing.assert_close(left[1], right[1], atol=0, rtol=0)
                    self.assertFalse(torch.equal(left[2][:, 0], right[2][:, 0]))

    def test_response_transitions_match_serial_prefix_through_refresh(self):
        for first_mode in ("speculative", "direct"):
            with self.subTest(first_mode=first_mode):
                direct = int(first_mode == "direct")
                cap = direct + 12
                expected = qwen_response(self.target, self.prompt, **options(cap))["completion_ids"]
                tokens = expected[direct:]
                def wrong(index):
                    return (tokens[index] + 1) % self.c.vocab

                scripts = [[tokens[0], wrong(1), 3], [wrong(2), 4, 5],
                           tokens[3:6], [wrong(7), 6, 7], tokens[8:11]]
                self.draft.head = ScriptedProposals(scripts, self.c.vocab)
                starts, accepted = [0, 2, 3, 7, 8], [1, 0, 3, 0, 3]
                full = self.prompt + expected
                observed = []

                def check_state(module, args):
                    teacher, anchor, position, phase, history = args
                    i = len(observed)
                    start = len(self.prompt) - 1 + direct + starts[i]
                    self.assertEqual((anchor, position, phase), (full[start], start, i % 4))
                    self.assert_committed_prefix(teacher, full[:start])
                    if phase == 0:
                        self.assertIsNone(history)
                    else:
                        prior = len(self.prompt) - 1 + direct + starts[i - 1]
                        ids = scripts[i - 1]
                        self.assertEqual(history.sampled_ids.tolist(), ids)
                        coordinates = range(prior + 1, prior + 1 + len(history.bank))
                        self.assertEqual(history.positions.tolist(), list(coordinates))
                        self.assertEqual(history.rejected_start, accepted[i - 1])
                        if accepted[i - 1] == len(ids):
                            self.assertIsNone(history.rejected_features)
                        else:
                            _, taps = self.reference(full[:prior + 1] + ids)
                            start_rejected = prior + 1 + accepted[i - 1]
                            torch.testing.assert_close(history.rejected_features, taps[:, start_rejected:],
                                                       atol=1e-6, rtol=1e-5)
                    observed.append(start)

                teacher = QwenBranchTeacher(self.target, self.c)
                with self.draft.register_forward_pre_hook(check_state):
                    result = reserve_response(self.draft, teacher, self.prompt, first_token_mode=first_mode,
                                              **options(cap))
                self.assertEqual(result["completion_ids"], expected)
                self.assertEqual([r["accepted"] for r in result["rounds"]], accepted)
                self.assertEqual([r["bonuses"] for r in result["rounds"]], [0, 0, 1, 0, 1])
                self.assertEqual(result["initial_target_tokens"], direct)
                self.assertEqual(result["stop_reason"], "cap")
                self.assertIsNone(teacher.cache)

    def test_native_eos_and_length_boundaries(self):
        tokens = qwen_response(self.target, self.prompt, **options(4))["completion_ids"]
        first, second, _, bonus = tokens
        self.assertNotIn(bonus, tokens[:3])
        wrong = (first + 1) % self.c.vocab
        for mode, script, cap, eos, ids, counts, reason in [
                ("direct", [], 1, (), [first], [], "cap"),
                ("direct", [], 4, (first,), [first], [], "eos"),
                ("speculative", [[first]], 4, (first,), [first], [(1, 0, 0)], "eos"),
                ("speculative", [[wrong, wrong, wrong]], 4, (first,), [first], [(0, 1, 0)], "eos"),
                ("speculative", [tokens[:3]], 5, (bonus,), tokens, [(3, 0, 1)], "eos"),
                ("speculative", [[first, second]], 2, (), [first, second], [(2, 0, 0)], "cap")]:
            with self.subTest(mode=mode, cap=cap, eos=eos, counts=counts):
                self.draft.head = ScriptedProposals(script, self.c.vocab)
                teacher = QwenBranchTeacher(self.target, self.c)
                result = reserve_response(self.draft, teacher, self.prompt, first_token_mode=mode,
                                          **options(cap, eos))
                self.assertEqual(result["completion_ids"], ids)
                self.assertEqual(result["stop_reason"], reason)
                self.assertEqual([(r["accepted"], r["corrections"], r["bonuses"]) for r in result["rounds"]], counts)
                self.assertIsNone(teacher.cache)
                self.assertIsNone(teacher.branch_features)
