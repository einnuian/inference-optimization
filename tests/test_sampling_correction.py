from fractions import Fraction
import math
import random
import unittest
from unittest.mock import patch

import torch

from training import sampling_correction as sampler


def outcome(p, q, token, acceptance_uniform, residual_uniform):
    p = torch.tensor(p, dtype=torch.float32)
    q = torch.tensor([q], dtype=torch.float32)
    draws = [torch.tensor([acceptance_uniform], dtype=torch.float64), torch.tensor(residual_uniform, dtype=torch.float64)]
    with patch("torch.rand", side_effect=draws):
        n, _, _, emitted = sampler.verify_weights(torch.stack([p, p]), q, torch.tensor([token]),
                                                 torch.empty(0, dtype=torch.long), remaining=1)
    return n, emitted.item()


class CertifiedSamplingTests(unittest.TestCase):
    def test_correction_detects_hidden_surplus_despite_positive_computed_mass(self):
        p, q = [1, 2**-54, 2**-55], [1, 2**-53, 0]
        self.assertEqual(outcome(p, q, 1, .75, .25), (0, 0))
        self.assertEqual(outcome(p, q, 1, .75, .75), (0, 2))

    def test_ambiguous_apparent_acceptance_uses_original_uniform(self):
        p, q = [1, 2**-53, 2**-54], [1, 0, 0]
        self.assertEqual(outcome(p, q, 0, math.nextafter(1., 0.), .25), (0, 1))
        self.assertEqual(outcome(p, q, 0, math.nextafter(1., 0.), .9), (0, 2))
        self.assertEqual(outcome(p, q, 0, math.nextafter(math.nextafter(1., 0.), 0.), .9), (1, 0))

    def test_fast_path_and_equal_boundary_match_exact_fraction_cdf(self):
        rng = random.Random(42)
        for i in range(70):
            p = [2.**-rng.randrange(100) for _ in range(7)]
            q = [2.**-rng.randrange(100) for _ in range(7)]
            index = rng.randrange(7)
            uniform = rng.choice([rng.random(), 0., math.nextafter(1., 0.)])
            v = rng.choice([rng.random(), 0., .5, math.nextafter(1., 0.)])
            pp = list(map(Fraction, p))
            qq = list(map(Fraction, q))
            acceptance = pp[index] * sum(qq) > Fraction(uniform) * qq[index] * sum(pp)
            if acceptance:
                expected = (1, index)
            else:
                residual = [max(0, a/sum(pp) - b/sum(qq)) for a,b in zip(pp,qq)]
                boundary = Fraction(v) * sum(residual)
                expected = (0, next(j for j in range(len(p)) if sum(residual[:j+1]) > boundary))
            self.assertEqual(outcome(p,q,index,uniform,v), expected, f"case {i}")

    def test_common_well_conditioned_rejection_avoids_exact_host_work(self):
        with patch.object(sampler, "_exact_rows", side_effect=AssertionError("unexpected slow path")):
            self.assertEqual(outcome([.25,.75],[.75,.25],0,.9,.45), (0,1))
