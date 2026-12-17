import copy
import unittest
import torch
from test_reserve_b import small, Target
from training.reserve_b import ReserveB
from training.reserve_teacher import QwenBranchTeacher
from training.refresh_warmup import CleanTurn, sample_cuts, distill_turn


class WarmupTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.cfg = small()
        self.target = Target(self.cfg)
        self.teacher = QwenBranchTeacher(self.target, self.cfg)
        self.model = ReserveB(self.cfg)
        self.ids = [2, 4, 5, 3, 12, 14, 9, 8, 13]

    def test_initialization_receipt_recreates_exact_cpu_weights_and_preserves_rng(self):
        from importlib.metadata import version
        from training.measure_reserve_candidates import build_candidate
        state = torch.get_rng_state()
        expected = ReserveB(self.cfg)
        advanced = torch.get_rng_state()
        record = {"kind": "cpu_rng_initialization", "signature": {"runtime": {"torch": version("torch")}},
                  "dtype": str(torch.get_default_dtype()), "torch_rng_state": state}
        restored = build_candidate(record, self.cfg, torch.device("cpu"))
        for a, b in zip(expected.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(advanced, torch.get_rng_state()))

    def test_prefix_views_match_independent_cache_and_gradients(self):
        turn = CleanTurn(self.teacher, torch.tensor(self.ids))
        expected = copy.deepcopy(self.model)
        for anchor in (0, 3, 6):
            view = turn.view(anchor)
            ref_id, ref_pos = self.teacher.begin(self.ids[:anchor + 1])
            self.assertEqual((ref_id, ref_pos), (self.ids[anchor], anchor))
            if anchor:
                torch.testing.assert_close(view.last_clean, self.teacher.last_clean)
                for window in (None, 2):
                    for result, reference in zip(view.native(2, window), self.teacher.native(2, window)):
                        torch.testing.assert_close(result, reference)
                self.assertEqual(view.native(2, None)[0].untyped_storage().data_ptr(),
                                 turn.cache.layers[2].keys.untyped_storage().data_ptr())
            else:
                self.assertIsNone(view.last_clean)
                self.assertIsNone(view.native(2, None))
            actual, _ = self.model(view, self.ids[anchor], anchor, 0)
            independent, _ = expected(self.teacher, ref_id, ref_pos, 0)
            torch.testing.assert_close(actual, independent)
            actual.sum().backward()
            independent.sum().backward()
            self.teacher.finish()
        for a, b in zip(self.model.parameters(), expected.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-5)

    def test_reference_logits_and_suffix_isolation(self):
        anchor = 3
        turn = CleanTurn(self.teacher, torch.tensor(self.ids))
        changed = CleanTurn(self.teacher, torch.tensor(self.ids[:anchor + 1] + [1] * 5))
        draft = self.model(turn.view(anchor), self.ids[anchor], anchor, 0)[0]
        other = self.model(changed.view(anchor), self.ids[anchor], anchor, 0)[0]
        torch.testing.assert_close(draft, other)
        target = turn.target_logits(anchor, 4)
        self.teacher.begin(self.ids[:anchor + 1])
        verifier = self.teacher.verify(self.ids[anchor], torch.tensor(self.ids[anchor + 1:anchor + 4]))
        torch.testing.assert_close(target, verifier)
        self.teacher.finish()

    def test_forced_ids_match_sampled_head_and_only_affect_following_rows(self):
        anchor = 3
        row = torch.randn(7, self.cfg.width)
        for mode in ("greedy", "stochastic"):
            ids, sample_logits = self.model.head.propose(row, anchor, mode, torch.Generator().manual_seed(28), set())
            forced = self.model.head.forced_logits(row, anchor, ids.tolist())
            torch.testing.assert_close(forced, sample_logits, rtol=0, atol=0)
        ids = ids.tolist()
        ids[3] = (ids[3] + 1) % self.cfg.vocab
        modified = self.model.head.forced_logits(row, anchor, ids)
        torch.testing.assert_close(modified[:4], forced[:4])
        self.assertFalse(torch.equal(modified[4], forced[4]))

    def test_nested_cuts_reuse_one_teacher_pass_and_gradients(self):
        for cap in (1, 8, 32):
            self.assertEqual(sample_cuts(24, cap, 42, 3), sample_cuts(24, 128, 42, 3)[:cap])
        row = {"id": "fixture", "prompt_ids": self.ids[:3], "completion_ids": self.ids[3:]}
        loss, work, traces = distill_turn(self.model, self.teacher, row, seed=1, cursor=2, anchors=8,
                                         eos=[], temperature=1., stop=[False])
        self.assertGreater(loss, 0)
        self.assertEqual(work["anchors"], 6)
        self.assertEqual(work["supervised_prediction_rows"], 21)
        self.assertEqual(work["teacher_backbone_calls"], 1)
        self.assertEqual(self.target.model.calls, [self.ids])
        self.assertEqual({r["cut"] for r in traces}, set(range(6)))
        self.assertIsNotNone(self.model.head.table.weight.grad)
        self.assertIsNone(self.model.recurrent.q.weight.grad)

    def test_stop_releases_teacher_state(self):
        row = {"id": "fixture", "prompt_ids": self.ids[:3], "completion_ids": self.ids[3:]}
        self.assertIsNone(distill_turn(self.model, self.teacher, row, seed=1, cursor=2, anchors=8,
                                       eos=[], temperature=1., stop=[True]))
        self.assertIsNone(self.teacher.cache)


class QwenWarmupTests(unittest.TestCase):
    def test_true_qwen_kl_and_all_gradients_match_independent_branches(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            self.skipTest("Transformers is required for the Qwen integration test")
        from training.reserve_b import ReserveConfig
        torch.set_num_threads(1)
        torch.manual_seed(2)
        c = ReserveConfig(width=24, ffn=48, target_width=32, n_query=4, n_kv=2, head_dim=8,
                          vocab=63, rank=16, summary=4, shortlist=5, taps=3, window=3,
                          refresh_layers=(0, 1, 2, 3, 4), recurrent_layer=2)
        config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=63,
                             max_position_embeddings=128)
        target = Qwen3ForCausalLM(config)
        teacher = QwenBranchTeacher(target, c)
        actual = ReserveB(c)
        independent = copy.deepcopy(actual)
        row = {"id": "cpu-qwen", "prompt_ids": [3, 5, 2], "completion_ids": [18, 9, 5, 7, 21, 42, 17, 19]}
        loss, counts, traces = distill_turn(actual, teacher, row, seed=11, cursor=3, anchors=8,
                                            temperature=.9, eos=[], stop=[False])
        expected_loss = 0.
        for trace in traces:
            cut, width = trace["cut"], trace["supervised_rows"]
            ids = row["prompt_ids"] + row["completion_ids"][:cut]
            forced = row["completion_ids"][cut:cut + width]
            anchor, position = teacher.begin(ids)
            bank, _ = independent(teacher, anchor, position, 0)
            q = independent.head.forced_logits(bank[:width], anchor, forced)
            # Verify consumes the anchor plus the actual preceding answer tokens.
            p_logits = teacher.verify(anchor, torch.tensor(forced))[:width]
            logp = (p_logits / .9).log_softmax(-1)
            kl = (logp.exp() * (logp - q.log_softmax(-1))).sum()
            kl.backward()
            expected_loss += float(kl.detach())
            teacher.finish()
        self.assertEqual(counts["teacher_backbone_calls"], 1)
        self.assertAlmostEqual(loss, expected_loss, places=5)
        for (name, left), (_, right) in zip(actual.named_parameters(), independent.named_parameters()):
            self.assertEqual(left.grad is None, right.grad is None, name)
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=5e-5, msg=name)
