"""Validate the shared Compact arm against the original objective and decoder."""
import unittest
from unittest.mock import patch

import torch

from test_compact import Frozen, TOY
from training.reuse.compact import Compact, CompactDraft
from training.reuse.matched_compact import build, loss, propose
from training.reuse.spine_pilot import Update, example
from training.reuse.supervision import distill


def reply(length):
    return dict(id="local", prompt_ids=[4, 3], completion_ids=[i % 17 for i in range(length)],
                assistant_loss_mask=[0, 0] + [1]*length)


class MatchedCompactTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = Frozen().eval()
        self.model = Compact(TOY)

    def test_weighted_chunks_match_dense_loss_and_every_gradient(self):
        for length, rule in ((1, "matched"), (38, "matched"), (85, "assistant")):
            row = reply(length)
            ids, mask, starts, receipt = example(row, 3, "cpu", rule=rule)
            cuts = (starts + 1 - len(row["prompt_ids"])).tolist()
            expected, stats = distill(self.model, self.teacher, row, cuts, "prefix")
            actual = loss(self.model, self.teacher, row, ids, mask, starts)
            self.assertEqual(int(stats[6]), receipt["labels"])
            torch.testing.assert_close(actual, expected)
            one = torch.autograd.grad(expected, tuple(self.model.parameters()))
            two = torch.autograd.grad(actual, tuple(self.model.parameters()))
            torch.testing.assert_close(two, one, atol=1e-6, rtol=2e-5)
            self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    def test_bfloat16_build_and_one_update(self):
        with self.assertRaises(ValueError):
            build("dspark", self.teacher, None, None)
        with patch("training.reuse.matched_compact.Compact", return_value=self.model):
            model = build("compact", self.teacher.bfloat16(), None, None)
        self.assertTrue(all(p.requires_grad and p.dtype == torch.bfloat16 for p in model.parameters()))
        original = self.teacher.head.weight.clone()
        row = reply(73)
        trainer = Update(model)
        before = trainer.master["positions"].detach().clone()
        for cursor in range(2):
            ids, mask, starts, _ = example(row, cursor, "cpu", rule="matched")
            (loss(model, self.teacher, row, ids, mask, starts)/2).backward()
            trainer.collect()
        _, norm = trainer.step(1)
        self.assertGreater(norm, 0)
        self.assertFalse(torch.equal(trainer.master["positions"], before))
        torch.testing.assert_close(self.teacher.head.weight, original)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    def test_reject_wrong_anchor_mask_and_tokens(self):
        row = reply(5)
        ids, mask, starts, _ = example(row, 0, "cpu", rule="matched")
        for bad in (starts[:0], starts[:1].repeat(2), torch.tensor([0]), torch.tensor([6]),
                    starts.float(), starts[None]):
            with self.assertRaises(ValueError):
                loss(self.model, self.teacher, row, ids, mask, bad)
        for tokens, coverage in ((ids+1, mask), (ids, mask.roll(1))):
            with self.assertRaises(ValueError):
                loss(self.model, self.teacher, row, tokens, coverage, starts)

    @torch.inference_mode()
    def test_proposal_matches_fresh_deployed_chain(self):
        for n in (2, 12):
            ids = torch.arange(n+1)[None]
            pre = self.teacher.model(input_ids=ids[:, :-1])
            wrapper = CompactDraft(self.model, self.teacher, "fresh")
            wrapper.begin(ids, pre, None, n)
            block, reused = wrapper.propose(ids, n)
            self.assertFalse(reused)
            result = propose(self.model, self.teacher, pre, ids[:, -1])
            self.assertEqual(result.shape, (7,))
            torch.testing.assert_close(result, block.ids[0])
