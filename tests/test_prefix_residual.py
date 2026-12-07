import copy
from dataclasses import replace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reserve_b import PrefixHead, PrefixResidual, ReserveConfig, stable_shortlist


def config():
    return ReserveConfig(width=16, rank=8, summary=4, target_width=12,
                         vocab=25, shortlist=5, prefix_residual_width=6)


class PrefixResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.c = config()
        self.old = PrefixHead(self.c)
        self.rows = torch.randn(4, self.c.width)
        self.embeddings = nn.Embedding(self.c.vocab, self.c.target_width)

    def candidate(self, mode="conditioned"):
        head = PrefixHead(replace(self.c, prefix_residual=mode))
        missing, unexpected = head.load_state_dict(self.old.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing and all(name.startswith("prefix_residual.") for name in missing))
        return head

    def embed(self, token):
        return self.embeddings(torch.as_tensor(token))

    def test_zero_initialization_preserves_logits_sampling_and_eos(self):
        forced = [3, 7, 9, 2]
        expected = self.old.forced_logits(self.rows, 1, forced)
        for control in ("conditioned", "anchor_control"):
            head = self.candidate(control)
            actual = head.forced_logits(self.rows, 1, forced, embed_tokens=self.embed)
            self.assertTrue(torch.equal(expected, actual))
            for mode in ("greedy", "stochastic"):
                for eos in ((), range(self.c.vocab)):
                    old_ids, old_scores = self.old.propose(
                        self.rows, 1, mode, torch.Generator().manual_seed(8), eos)
                    ids, scores = head.propose(
                        self.rows, 1, mode, torch.Generator().manual_seed(8), eos,
                        embed_tokens=self.embed)
                    self.assertTrue(torch.equal(ids, old_ids))
                    self.assertTrue(torch.equal(scores, old_scores))

    def test_conditioning_sees_only_preceding_tokens_and_control_keeps_old_head(self):
        for mode, expected_ids in (("conditioned", [3, 7, 9]), ("anchor_control", [1, 1, 1])):
            head = self.candidate(mode)
            nn.init.normal_(head.prefix_residual.output.weight, std=.1)
            calls = []
            def observed(token):
                calls.append(int(token))
                return self.embed(token)
            first = head.forced_logits(self.rows, 1, [3, 7, 9, 2], embed_tokens=observed)
            self.assertEqual(calls, expected_ids)
            # Changing a reference token can affect only subsequent predictions.
            second = head.forced_logits(self.rows, 1, [3, 7, 4, 6], embed_tokens=self.embed)
            self.assertTrue(torch.equal(first[:3], second[:3]))
            self.assertFalse(torch.equal(first[3], second[3]))
            self.assertTrue(torch.equal(first[0], self.old.forced_logits(self.rows, 1, [3, 7, 9, 2])[0]))

    def test_head_only_learning_reaches_outside_shortlist_and_keeps_target_frozen(self):
        head = self.candidate()
        for name, parameter in head.named_parameters():
            parameter.requires_grad_(name.startswith("prefix_residual."))
        before = copy.deepcopy(head.state_dict())
        forced = [3, 7, 9, 2]
        original = head.forced_logits(self.rows, 1, forced, embed_tokens=self.embed).detach()
        shortlist = stable_shortlist(F.linear(head.project(self.rows), head.table.weight), self.c.shortlist)
        target = next(i for i in range(self.c.vocab) if i not in shortlist[1].tolist())
        optimizer = torch.optim.SGD(head.prefix_residual.parameters(), lr=5.)
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            scores = head.forced_logits(self.rows, 1, forced, embed_tokens=self.embed)
            F.cross_entropy(scores[1:2], torch.tensor([target])).backward()
            self.assertIsNone(self.embeddings.weight.grad)
            self.assertGreater(float(head.prefix_residual.output.weight.grad.abs().sum()), 0.)
            if step == 0:
                self.assertEqual(float(head.prefix_residual.token.weight.grad.abs().sum()), 0.)
            else:
                self.assertGreater(float(head.prefix_residual.token.weight.grad.abs().sum()), 0.)
            optimizer.step()
        after = head.forced_logits(self.rows, 1, forced, embed_tokens=self.embed).detach()
        self.assertGreater(float(after[1, target]), float(original[1, target]))
        self.assertTrue(torch.equal(after[0], original[0]))
        for name, parameter in head.named_parameters():
            if not name.startswith("prefix_residual."):
                self.assertTrue(torch.equal(parameter, before[name]))
                self.assertIsNone(parameter.grad)

    def test_configuration_and_embedding_contract(self):
        for mode in ("conditioned", "anchor_control"):
            head = self.candidate(mode)
            with self.assertRaisesRegex(ValueError, "embedding callback"):
                head.propose(self.rows, 1, "greedy", None, ())
            with self.assertRaisesRegex(ValueError, "one target token embedding"):
                head.propose(self.rows, 1, "greedy", None, (), embed_tokens=lambda _: torch.zeros(1, 12))
        with self.assertRaises(ValueError):
            replace(self.c, prefix_residual="unknown")
        with self.assertRaises(ValueError):
            replace(self.c, prefix_residual_width=0)
        with torch.device("meta"):
            residual = PrefixResidual(ReserveConfig())
        self.assertEqual(sum(p.numel() for p in residual.parameters()), 671744)


if __name__ == "__main__":
    unittest.main()
