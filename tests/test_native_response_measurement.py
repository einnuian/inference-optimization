import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import torch

from training import measure_native_responses as bench
from training import native_deepspec_response as native


class NativeResponseTests(unittest.TestCase):
    def test_cap_eos_and_last_unemitted_round(self):
        self.assertEqual(native.visible_round_counts([7, 7], [7, 7], [8, 8], 9),
                         dict(proposed_tokens=14, accepted_tokens=7, accepted_before_cap=14, verification_rounds=2))
        self.assertEqual(native.visible_round_counts([7], [1], [1], 2)["accepted_tokens"], 1)
        self.assertEqual(native.visible_round_counts([], [], [], 1)["verification_rounds"], 0)
        with self.assertRaises(ValueError):
            native.visible_round_counts([7], [0], [1], 3)

    def test_bfloat16_draft_draws_and_score_reconstruction_share_fp32_weights(self):
        draws = native.MatchedDraws(.7)
        logits = torch.tensor([[[.13, .9, -2.0], [.87, -.16, -1.7]]], dtype=torch.bfloat16)
        with patch("torch.multinomial", wraps=torch.multinomial) as sample:
            tokens = draws.sample(logits, .7)
        scored = draws.probabilities(logits, .7)
        self.assertEqual(scored.dtype, torch.float32)
        self.assertEqual(tokens.shape, (1, 2))
        self.assertEqual(len(sample.call_args_list), 1)
        self.assertEqual(scored.data_ptr(), sample.call_args.args[0].data_ptr())
        self.assertTrue(torch.equal(scored, (logits.float() / .7).softmax(-1)))
        with self.assertRaises(RuntimeError):
            draws.sample(torch.tensor([[[0., float("nan")]]]), .7)
        with self.assertRaises(ValueError):
            native.MatchedDraws(float("nan"))

    def test_stochastic_adapter_draw_bindings_rare_probabilities_and_cache_updates(self):
        originals = lambda *args: None
        probabilities = lambda logits, t: (logits.float() / t).softmax(-1)
        eagle, dspark, markov = [SimpleNamespace(sample_tokens=originals) for _ in range(3)]
        ops = SimpleNamespace(logits_to_probs=probabilities)
        eagle.logits_to_probs = probabilities
        base = SimpleNamespace(verify_draft_tokens=originals, VerificationResult=SimpleNamespace)
        modules = {
            "deepspec.eval": SimpleNamespace(base_evaluator=base),
            "deepspec.eval.dspark": SimpleNamespace(draft_ops=ops),
            "deepspec.eval.eagle3": SimpleNamespace(evaluator=eagle),
            "deepspec.modeling.dspark": SimpleNamespace(markov_head=markov),
            "deepspec.modeling.dspark.qwen3": SimpleNamespace(modeling=dspark),
            "deepspec.utils.sampling": SimpleNamespace(sample_tokens=originals, logits_to_probs=probabilities),
        }
        with patch.dict(sys.modules, modules), native.stochastic_verifier(SimpleNamespace(device="cpu"), 1., {1}):
            cases = [
                ([0., -54 * math.log(2)], [0., -55 * math.log(2)], .75, 1, [0], 0),
                ([0., -54 * math.log(2)], [0., -55 * math.log(2)], .25, 1, [1], 1),
                ([0., 0.], [0., 0.], .999, 1, [1], 1),
                ([0., -200.], [-200., 0.], .5, 0, [1], 0),
            ]
            for i, (q, p, u, tok, output, accepted) in enumerate(cases):
                helper = (eagle, dspark, markov)[i % 3]
                with patch("torch.multinomial", return_value=torch.tensor([tok])):
                    ids = helper.sample_tokens(torch.tensor([[q]]), 1.)
                inp = torch.cat([torch.tensor([[0]]), ids], dim=1)
                scorer = eagle if helper is eagle else ops
                scored_q = scorer.logits_to_probs(torch.tensor([[q]]), 1.)
                opts = dict(target_model=lambda **kw: SimpleNamespace(logits=torch.tensor([[p, p]])),
                            proposal=SimpleNamespace(verify_input_ids=inp, draft_token_count=1, draft_probs=scored_q),
                            position_ids=torch.arange(3)[None, :], start=0, past_key_values_target=None,
                            temperature=1., max_proposal_tokens=7, current_token_ids=inp[:, :1], stop_token_ids=[1])
                with patch("torch.rand", return_value=torch.tensor([u], dtype=torch.float64)):
                    verified = base.verify_draft_tokens(**opts)
                self.assertEqual(verified.accepted_draft_tokens, accepted)
                self.assertEqual(verified.committed_tokens[0].tolist(), output)
                self.assertEqual(verified.terminated_by_stop_token, accepted == len(output))
            ids = eagle.sample_tokens(torch.ones(1, 1, 2), 1.)
            inp = torch.cat([torch.tensor([[0]]), ids], dim=1)
            opts.update(target_model=lambda **kw: SimpleNamespace(logits=torch.full((1, 2, 2), float("nan"))),
                        proposal=SimpleNamespace(verify_input_ids=inp, draft_token_count=1,
                                        draft_probs=eagle.logits_to_probs(torch.ones(1, 1, 2), 1.)))
            with self.assertRaisesRegex(RuntimeError, "Invalid target"):
                base.verify_draft_tokens(**opts)
        self.assertIs(eagle.sample_tokens, originals)
        self.assertIs(base.verify_draft_tokens, originals)
        self.assertIs(ops.logits_to_probs, probabilities)

    def test_vectors_share_one_prefix_decision_and_one_correction_draw(self):
        q = torch.tensor([[.5, .5], [.99, .01], [.5, .5]])
        p = torch.tensor([[.5, .5], [.05, .95], [.5, .5], [.5, .5]])
        ids = torch.tensor([1, 0, 1])
        with patch("torch.rand", return_value=torch.tensor([.9, .9, .9], dtype=torch.float64)) as uniform:
            with patch("torch.multinomial", wraps=torch.multinomial) as correction:
                n, stopped, token, emitted = native.batch_verify(p, q, ids, torch.tensor([], dtype=torch.long))
        self.assertEqual((n, stopped, token.tolist(), emitted.tolist()), (1, False, [1], [1, 1]))
        self.assertEqual((uniform.call_count, correction.call_count), (1, 1))
        draws = native.MatchedDraws(1.)
        for _ in range(3):
            draws.sample(torch.tensor([[[1., 2.]]]), 1.)
        self.assertEqual(draws.probabilities(torch.empty(1, 3, 2), 1.).shape, (1, 3, 2))

    def test_greedy_bypasses_adapter_and_disables_dataset_only_diagnostics(self):
        class Toy:
            device = "cpu"
            args = SimpleNamespace(temperature=None)
            confidence_head_recorder = object()
            def _propose(self):
                return SimpleNamespace(draft_token_count=3)
            def generate_one_sample(self, *, input_ids, stop_token_ids):
                assert self.confidence_head_recorder is None
                assert self.args.temperature == 0.
                self._propose()
                return SimpleNamespace(output_ids=torch.tensor([[3, 4, 0, 2]]), verify_count=1,
                                       accepted_draft_lengths=[1], acceptance_lengths=[1])
        obj = Toy()
        with patch.object(native, "stochastic_verifier", side_effect=AssertionError):
            result, counts = native.generate(obj, [3, 4], [2], 0.)
        self.assertEqual(result, [0, 2])
        self.assertEqual(counts["proposed_tokens"], 3)
        self.assertIsNotNone(obj.confidence_head_recorder)

    def test_peagle_rejects_synthetic_or_non_greedy_proposal_runtime(self):
        cfg = SimpleNamespace(method="eagle3", parallel_drafting=True, num_speculative_tokens=7,
                              draft_sample_method="greedy", rejection_sample_method="standard")
        llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(speculative_config=cfg)))
        engine = SimpleNamespace(llm=llm)
        bench.verify_peagle_runtime(engine, True)
        cfg.rejection_sample_method = "synthetic"
        with self.assertRaises(ValueError):
            bench.verify_peagle_runtime(engine, True)
        for law, expected in [("greedy", 0.), ("stochastic", 1.)]:
            params = bench.peagle_request_params(law, 1., 29, [10])
            self.assertEqual((params["temperature"], params["top_k"], params["top_p"], params["min_p"]), (expected, -1, 1., 0.))

    def test_interpretation_of_parity_and_gpu_seconds(self):
        for law in ("greedy", "stochastic"):
            prompt = ("a", "fixture", [1])
            rows = [bench.response_row("qwen", 0, prompt, law, 2., [4], {}, [4]),
                    bench.response_row("draft", 0, prompt, law, 1., [5, 4], dict(proposed_tokens=1, accepted_tokens=1,
                                       accepted_before_cap=1, verification_rounds=1), [4])]
            result = bench.summarize(rows, law, ["a"], repeats=1)
            self.assertEqual(result["totals"]["draft"]["gpu_seconds_per_1000_tokens"], 500.)
            self.assertEqual(len(result["greedy_mismatches"]), int(law == "greedy"))
            self.assertEqual(result["request_throughput_ratio_draft_over_qwen"], None if law == "greedy" else 4.)
            with self.assertRaises(ValueError):
                bench.summarize(rows[:-1], law, ["a"], repeats=1)
