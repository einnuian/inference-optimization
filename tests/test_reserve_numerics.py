import math
import unittest
from unittest.mock import patch

import torch

from training.reserve_rollout import _exact_correction, verify


class CategoricalVerificationTests(unittest.TestCase):
    def check_token(self, proposal, q_logits, p_logits, uniform, emitted, rejected):
        with patch("torch.rand", return_value=torch.tensor(uniform, dtype=torch.float64)):
            outcome = verify(torch.tensor([proposal]), q_logits[None], p_logits.repeat(2, 1),
                             "stochastic", (), 1, torch.Generator().manual_seed(25))
        self.assertEqual((outcome.emitted, outcome.rejected), ([emitted], rejected))

    def test_rounded_fp32_weights_have_different_totals(self):
        q_logits = torch.tensor([1.17689049243927, -0.6706920266151428])
        p_logits = torch.tensor([1.177290439605713, -0.6702920198440552])
        p, q = p_logits.softmax(0).double(), q_logits.softmax(0).double()
        self.assertTrue(torch.all(p < q))
        self.assertGreater(float(p[1] / p.sum()), float(q[1] / q.sum()))
        u = math.nextafter(1., 0.)
        self.check_token(0, q_logits, p_logits, u, 1, True)
        self.check_token(1, q_logits, p_logits, u, 1, False)

    def test_tiny_tail_requires_exact_mass_correction(self):
        p = torch.tensor([0., -55 * math.log(2.)])
        q = torch.tensor([0., -54 * math.log(2.)])
        pp, qq = p.softmax(0).double(), q.softmax(0).double()
        self.assertTrue(torch.all(pp / pp.sum() <= qq / qq.sum()))
        self.check_token(1, q, p, .75, 0, True)
        self.check_token(1, q, p, .25, 1, False)

    def test_exact_recheck_preserves_proportional_and_masked_categories(self):
        p = torch.tensor([.25, 0., .75], dtype=torch.float64)
        generator = torch.Generator().manual_seed(12)
        self.assertIsNone(_exact_correction(p, p / 2, 0, math.nextafter(1., 0.), generator))
        p_logits = torch.tensor([-torch.inf, 0., -torch.inf])
        q_logits = torch.tensor([0., -torch.inf, -torch.inf])
        self.check_token(0, q_logits, p_logits, 0., 1, True)
