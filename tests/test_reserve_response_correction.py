"""Exercise delicate rejection and residual probabilities through the full-response path."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.reserve_response import reserve_response


def logits(exponents):
    return torch.tensor([float("-inf") if k is None else k * math.log(2) for k in exponents],
                        dtype=torch.float32)


class OneSlotDraft:
    def __init__(self, proposal, weights):
        self.c = SimpleNamespace(active=1)
        self.head = self
        self.proposal = proposal
        self.logits = logits(weights).unsqueeze(0)

    def __call__(self, teacher, anchor, position, step, history):
        return self.logits, torch.tensor([position + 1])

    def propose(self, rows, anchor, mode, generator, eos):
        return torch.tensor([self.proposal]), rows


class FixedTarget:
    device = torch.device("cpu")

    def __init__(self, weights):
        self.rows = logits(weights).repeat(2, 1)

    def begin(self, prompt):
        return prompt[-1], len(prompt) - 1

    def verify(self, anchor, ids):
        return self.rows

    def finish(self):
        pass


class ResponseCorrectionTests(unittest.TestCase):
    def response(self, proposal, q, p, uniforms, mode="stochastic"):
        draws = [torch.tensor([value] if index == 0 else value, dtype=torch.float64)
                 for index, value in enumerate(uniforms)]
        with patch("torch.rand", side_effect=draws):
            return reserve_response(OneSlotDraft(proposal, q), FixedTarget(p), [0],
                                    cap=1, mode=mode, temperature=1., eos=frozenset(),
                                    generator=torch.Generator().manual_seed(1))

    def test_rejection_retains_both_positive_residual_tokens(self):
        # Normalizing the target and draft in FP64 erases token zero's surplus.
        # Exact normalization of the actual rounded softmax weights assigns it nearly half.
        for draw, token in [(0.25, 0), (0.75, 2)]:
            with self.subTest(draw=draw):
                response = self.response(1, [0,-53,None], [0,-54,-55], [0.75, draw])
                self.assertEqual(response["completion_ids"], [token])
                self.assertEqual(response["rounds"][0]["corrections"], 1)

    def test_acceptance_below_one_rejects_largest_representable_draw(self):
        # An FP64 reduction rounds both masses of token zero to one.
        u = math.nextafter(1.0, 0.0)
        for draw, token in [(0.25, 1), (0.75, 2)]:
            with self.subTest(draw=draw):
                response = self.response(0, [0,None,None], [0,-53,-54], [u, draw])
                self.assertEqual(response["completion_ids"], [token])
                self.assertEqual(response["rounds"][0]["corrections"], 1)

    def test_greedy_verification_uses_target_argmax_without_random_draws(self):
        response = self.response(2, [-2,-3,0], [0,-54,-55], [], mode="greedy")
        self.assertEqual(response["completion_ids"], [0])
        self.assertEqual(response["rounds"][0]["corrections"], 1)
