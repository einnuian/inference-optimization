"""Check serial-cache cropping and branch/serial measurements on a miniature Qwen3 model."""
import importlib.util
import unittest

import torch

from test_reserve_b import small
from training.reserve_logit_drift import measure_drift
from training.reserve_teacher import QwenBranchTeacher
from training.reserve_b import ReserveB
from training.reserve_response import reserve_response


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
class LogitDriftTest(unittest.TestCase):
    def test_each_reference_matches_serial_replay_through_refresh(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(174)
        cfg = small()
        config = Qwen3Config(hidden_size=cfg.target_width, intermediate_size=32, num_hidden_layers=5,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=4, vocab_size=cfg.vocab,
                             max_position_embeddings=128)
        config._attn_implementation = "sdpa"
        target = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        model = ReserveB(cfg).to(torch.bfloat16).eval()
        teacher = QwenBranchTeacher(target, cfg)
        prompt = [4, 7, 5]
        options = dict(cap=20, mode="greedy", temperature=1., eos=frozenset())
        rows = []

        # The independent reference rebuilds the full serial cache from the original prompt
        # and the exact committed sequence before it evaluates every speculative prefix.
        class CheckedTeacher(QwenBranchTeacher):
            def begin(self, ids):
                self.prefix = list(ids)
                return super().begin(ids)

            def verify(self, anchor, proposals):
                raw = super().verify(anchor, proposals)
                if len(self.prefix) == self.anchor_position:
                    self.prefix.append(anchor)
                self.proposed = proposals.tolist()
                for j, score in enumerate(raw):
                    state = target(input_ids=torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
                    for token in self.prefix[len(prompt):] + self.proposed[:j]:
                        state = target(input_ids=torch.tensor([[token]]), past_key_values=state.past_key_values,
                                       use_cache=True, logits_to_keep=1)
                    ref = state.logits[0, -1].float()
                    p, q = score.softmax(-1).double(), ref.softmax(-1).double()
                    tv = ((p / p.sum() - q / q.sum()).abs().sum() / 2).item()
                    rows.append((int(score.argmax() != ref.argmax()), tv, (score-ref).abs().max().item()))
                return raw

            def commit(self, accepted, rejected):
                self.prefix.extend(self.proposed[:accepted])
                return super().commit(accepted, rejected)

        audit = measure_drift(model, CheckedTeacher(target, cfg), prompt, **options,
                              generator=torch.Generator().manual_seed(42), max_rounds=6)
        self.assertGreater(audit["rounds"], 4)
        self.assertEqual(audit["conditional_rows"], len(rows))
        self.assertEqual(audit["argmax_mismatches"], sum(r[0] for r in rows))
        self.assertAlmostEqual(audit["mean_total_variation"], sum(r[1] for r in rows) / len(rows), places=12)
        self.assertAlmostEqual(audit["max_total_variation"], max(r[1] for r in rows), places=12)
        self.assertEqual(audit["max_abs_logit_delta"], max(r[2] for r in rows))
        timed = reserve_response(model, teacher, prompt, **options, generator=torch.Generator().manual_seed(42))
        self.assertEqual(audit["committed_ids"], timed["completion_ids"][:len(audit["committed_ids"])])
