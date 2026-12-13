"""Keep the compact objective fixed while sampling eight times as many starts."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from test_compact import Frozen, ROW, TOY
from training.reuse.compact import Compact
from training.reuse.supervision import backward_prefix, distill
from training.reuse.train import check_prefix_counts, validate_recipe


class TestPrefixCoverage(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_complete_reply_and_all_gradients(self):
        row = dict(ROW, completion_ids=ROW["completion_ids"] * 35)
        teacher = Frozen()
        for cuts in ([139], [139, 1, 137, 9, 4], list(range(139, 3, -1))):
            net = Compact(TOY)
            loss, stats = distill(net, teacher, row, cuts, "prefix")
            (loss / 8).backward()
            for chunk in (1, 5, 64):
                other = deepcopy(net)
                other.zero_grad(set_to_none=True)
                actual = backward_prefix(other, teacher, row, cuts, 8, chunk)
                torch.testing.assert_close(actual, stats, atol=2e-6, rtol=1e-5)
                for name, param in net.named_parameters():
                    torch.testing.assert_close(other.get_parameter(name).grad, param.grad,
                                               atol=1e-7, rtol=1e-5, msg=name)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_bfloat16_matches_full_readout_after_accumulation(self):
        teacher = Frozen().bfloat16()
        net = Compact(TOY)
        alternate = deepcopy(net)
        row = dict(ROW, completion_ids=ROW["completion_ids"] * 129)
        for cuts in (list(range(512)), [515, 33, 514]):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, expected = distill(net, teacher, row, cuts, "prefix")
            (loss / 8).backward()
            actual = backward_prefix(alternate, teacher, row, cuts, 8)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        def grad(model):
            return torch.cat([p.grad.flatten() for p in model.parameters()])
        error = torch.linalg.norm(grad(net) - grad(alternate)) / torch.linalg.norm(grad(net))
        self.assertLess(error.item(), .02)

    def test_only_registered_control(self):
        cfg = dict(mode="prefix", gpu="L40S", anchors=512, features="fixed",
                   sampler="matched", chunk=64, limit=2304, turns_per_update=8)
        validate_recipe(SimpleNamespace(**cfg))
        for key, value in dict(mode="uniform", features=None, sampler="assistant",
                               limit=256, chunk=32, turns_per_update=64).items():
            with self.assertRaises(ValueError, msg=key):
                validate_recipe(SimpleNamespace(**dict(cfg, **{key:value})))
        counts = dict(step=2304, validated=2304, anchors=7639710, rows=53198004, tokens=28875903)
        check_prefix_counts(counts)
        for key in counts:
            with self.assertRaises(ValueError):
                check_prefix_counts(dict(counts, **{key:counts[key]-1}))

    def test_refuses_trainable_teacher(self):
        target = Frozen()
        target.head.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "Freeze Qwen"):
            backward_prefix(Compact(TOY), target, ROW, [0], 8)
