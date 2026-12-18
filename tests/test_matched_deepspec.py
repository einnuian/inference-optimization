"""Run with HPML_TRAIN_ROOT set for the pinned DeepSpec single-rank CPU parity test."""
import os
from pathlib import Path
import tempfile
import unittest

import torch

from training.reuse import matched_deepspec as adapter
from training.reuse.spine_pilot import example
from training.reuse.l40s_spine import capture


def fixture(length):
    row = dict(id="row", prompt_ids=[9, 5], completion_ids=list(range(1, length+1)),
               assistant_loss_mask=[0, 0]+[1]*length)
    return row, *example(row, 0, "cpu")


class MatchedTest(unittest.TestCase):
    def test_targets_and_visibility(self):
        for n in (2, 13, 76):
            row, ids, mask, starts, receipt = fixture(n)
            positions, valid = adapter._targets(row, ids, mask, starts)
            self.assertEqual(int(valid.sum()), receipt["labels"])
            self.assertEqual(len(starts), min(64, n-1))
            allow = adapter._mask(starts, ids.numel())[0, 0]
            for i, start in enumerate(starts.tolist()):
                expected = ids[0, start+1:start+8]
                torch.testing.assert_close(ids[0, positions[i, valid[i]]], expected)
                visible = list(range(start)) + list(range(ids.numel()+i*7, ids.numel()+i*7+7))
                for rowmask in allow[7*i:7*i+7]:
                    self.assertEqual(rowmask.nonzero().flatten().tolist(), visible)

    def test_reject_invalid_anchors_or_masks(self):
        row, ids, mask, starts, _ = fixture(4)
        for bad in ([2, 2, 3], [1, 2, 3], [2, 3, 5], [2, 3]):
            with self.assertRaises(ValueError):
                adapter._targets(row, ids, mask, torch.tensor(bad))
        with self.assertRaises(ValueError):
            adapter._targets(row, ids, torch.ones_like(mask), starts)
        with self.assertRaises(ValueError):
            adapter._targets(row, ids.flip(1), mask, starts)

    @unittest.skipUnless(os.environ.get("HPML_TRAIN_ROOT"), "Requires the pinned DeepSpec checkout")
    def test_native_loss_and_greedy_tokens(self):
        import torch.distributed as dist
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(7)
        config = Qwen3Config(vocab_size=96, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=35, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, max_position_embeddings=128)
        teacher = Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            dist.init_process_group("gloo", rank=0, world_size=1,
                                    init_method=(Path(tmp)/"rendezvous").as_uri())
            try:
                for method in ("dspark", "dflash"):
                    with self.subTest(method=method):
                        net = adapter.build(method, teacher, Path(os.environ["HPML_TRAIN_ROOT"]), tmp)
                        net.mask_token_id = 95
                        self.assertEqual(net.head.data_ptr(), teacher.get_output_embeddings().weight.data_ptr())
                        self.assertEqual(net.embed_tokens.weight.data_ptr(),
                                         teacher.get_input_embeddings().weight.data_ptr())
                        self.assertTrue(all(p.requires_grad and p.dtype == torch.bfloat16
                                            for p in net.parameters()))
                        self.check_reference(net, teacher)
            finally:
                dist.destroy_process_group()

    def check_reference(self, net, teacher):
        from deepspec.modeling.dspark.common import DSparkForwardOutput
        from deepspec.modeling.dspark.loss import compute_dspark_loss
        from deepspec.utils.metrics import reset
        row, ids, mask, starts, _ = fixture(12)
        actual = adapter.loss(net, teacher, row, ids, mask, starts)
        actual.backward()
        grads = torch.cat([p.grad.flatten().float() for p in net.parameters()])
        self.assertTrue(torch.isfinite(grads).all())
        net.zero_grad(set_to_none=True)
        features, final = capture(teacher, ids, net.target_layer_ids, ids.device)
        blocks, labels, valid, previous, targets = [], [], [], [], []
        # Compute each block separately using only earlier context and no visibility mask.
        for s in starts.tolist():
            noise = torch.full((1, 7), net.mask_token_id)
            noise[0, 0] = ids[0, s]
            h = net._forward_backbone(noise_embedding=net.embed_tokens(noise),
                target_hidden_states=features[None, :s], position_ids=torch.arange(s+7)[None],
                attention_mask=None, is_causal=False)
            blocks.append(h)
            indices = torch.arange(s+1, s+8)
            valid.append(indices < ids.numel())
            indices = indices.clamp_max(ids.numel()-1)
            labels.append(ids[0, indices])
            previous.append(torch.cat((ids[0, s:s+1], labels[-1][:-1])))
            targets.append(final[indices-1])
        hidden = torch.stack(blocks, dim=1)
        prev = torch.stack(previous)[None]
        logits = net.compute_logits(hidden)
        if net.markov_head is not None:
            logits = net.markov_head.apply_block_logits(logits, token_ids=prev, hidden_states=hidden)
        outputs = DSparkForwardOutput(
            draft_logits=logits, target_ids=torch.stack(labels)[None],
            eval_mask=torch.stack(valid)[None], block_keep_mask=torch.ones(1,len(starts),dtype=torch.bool),
            confidence_pred=net.predict_confidence_step(hidden, prev_token_ids=prev),
            aligned_target_logits=net.compute_logits(torch.stack(targets)[None]))
        recipe = net.recipe
        expected = compute_dspark_loss(outputs=outputs, loss_decay_gamma=recipe.loss_decay_gamma,
            ce_loss_alpha=recipe.ce_loss_alpha, l1_loss_alpha=recipe.l1_loss_alpha,
            confidence_head_alpha=recipe.confidence_head_alpha)
        reset()
        expected.backward()
        grad_ref = torch.cat([p.grad.flatten().float() for p in net.parameters()])
        torch.testing.assert_close(actual, expected, rtol=.005, atol=.001)
        self.assertGreater(torch.nn.functional.cosine_similarity(grads, grad_ref, dim=0).item(), .999)
        self.assertLess(((grads-grad_ref).norm()/grad_ref.norm()).item(), .04)
        net.eval()
        first = int(starts[0])
        pre = teacher.model(input_ids=ids[:, :first], use_cache=False, output_hidden_states=True)
        anchor = ids[0, first:first+1]
        proposal = adapter.propose(net, teacher, pre, anchor)
        token = anchor
        greedy = []
        for state in blocks[0].unbind(1):
            scores = net.compute_logits(state)
            if net.markov_head is not None:
                scores = net.markov_head.apply_step_logits(scores, token_ids=token, hidden_states=state)
            token = scores.argmax(-1)
            greedy.append(token)
        torch.testing.assert_close(proposal, torch.cat(greedy))


if __name__ == "__main__":
    unittest.main()
