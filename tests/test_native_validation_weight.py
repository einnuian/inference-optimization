import math
from types import SimpleNamespace
import unittest
import torch

from training.native_baselines import native_validation_weight


class NativeValidationTests(unittest.TestCase):
    def test_pooling_tracks_the_sampled_slots_and_native_depth_decay(self):
        # These two long responses have identical sampled supervision and different lengths.
        blocks = SimpleNamespace(eval_mask=torch.tensor([[[1, 1, 1], [1, 0, 0]]]))
        expected = 2 + math.exp(-.25) + math.exp(-.5)
        for method in ("dspark", "dflash"):
            for length in (513, 2049):
                batch = {"loss_mask": torch.ones((1, length))}
                self.assertAlmostEqual(float(native_validation_weight(method, batch, blocks, 4)), expected, places=6)
            self.assertEqual(float(native_validation_weight(method, {}, blocks, None)), 4)
            second = SimpleNamespace(eval_mask=torch.tensor([[[1, 0, 0], [0, 0, 0]]]))
            weights = [float(native_validation_weight(method, {}, result, 4)) for result in (blocks, second)]
            self.assertAlmostEqual((.25 * weights[0] + weights[1]) / sum(weights), (.25 * expected + 1) / (expected + 1))

    def test_peagle_and_eagle3_use_distinct_native_denominators(self):
        batch = {"loss_mask": torch.tensor([[0, 0, 1, 1, 1]])}
        self.assertEqual(native_validation_weight("eagle3", batch), 5)
        self.assertEqual(float(native_validation_weight("peagle", batch, {"full_acc_total": torch.tensor(3)})), 3)
