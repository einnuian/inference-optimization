"""Check the grouped projection layout and the dimensions of the reduction."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.reuse.projection_group import geometry, unpack
from training.reuse.grouped_qwen import GroupedQwen
from training.reuse.tree import TreeQwen
from training.reuse.verify_latency import order, require_equal, select

try:
    from test_static_qwen import TinyQwen
except ImportError:
    from .test_static_qwen import TinyQwen


class ProjectionGroupTests(unittest.TestCase):
    def test_balanced_replay_order(self):
        tests = order(["original", "grouped", "fused"])
        self.assertEqual(len(set(tests)), 6)
        for slot in zip(*tests):
            self.assertEqual([slot.count(k) for k in tests[0]], [2, 2, 2])
        cases = [(str(i), torch.empty(1, i)) for i in range(1, 31)]
        self.assertEqual([x[1].size(1) for x in select(cases[::-1])], [1, 6, 12, 18, 24, 30])
        with self.assertRaises(ValueError):
            select(cases[:20])
        with self.assertRaises(ValueError):
            require_equal(torch.ones(2), torch.ones(2, dtype=torch.int64), "dtype")

    @torch.inference_mode()
    def test_same_logits_states_and_cache_with_reference_products(self):
        # Only the CUDA test can establish parity for the actual Triton arithmetic.
        torch.manual_seed(8)
        net = TinyQwen().eval()
        original = TreeQwen(net, capacity=32, fixed=False)
        grouped = GroupedQwen(net, capacity=32, fixed=False)
        def products(x, *layers):
            return tuple(layer(x) for layer in layers)
        with patch("training.reuse.grouped_qwen.projected", side_effect=products) as apply:
            for start, width in ((0, 6), (6, 4), (8, 1), (9, 8)):
                args = torch.randint(40, (1, width)), torch.arange(start, start+width)
                a, b = original.step(*args), grouped.step(*args)
                require_equal(a.logits, b.logits, "logits")
                require_equal(original.storage, grouped.storage, "cache")
                for x, y in zip(a.hidden_states, b.hidden_states, strict=True):
                    require_equal(x, y, "hidden state")
            self.assertEqual(apply.call_count, 2 * 4 * len(net.model.layers))

    def layer(self, n, k=4096, bias=None):
        return NS(weight=torch.empty(n, k, dtype=torch.bfloat16, device="meta"), bias=bias)

    def test_exact_split_order_for_different_projections(self):
        for rows in (1, 8, 12, 16, 32):
            x = torch.empty(1, rows, 4096, dtype=torch.bfloat16, device="meta")
            for dims, parts in [((4096, 1024, 1024), 4), ((12288, 12288), 1)]:
                self.assertEqual(geometry(x, [self.layer(n) for n in dims]), (rows, dims, parts))
                flat = torch.arange(rows*sum(dims))
                views = unpack(flat, x.shape[:-1], dims)
                cursor = 0
                for n, value in zip(dims, views):
                    self.assertEqual(value.shape, (1, rows, n))
                    self.assertTrue(value.is_contiguous())
                    self.assertEqual(value.storage_offset(), cursor)
                    self.assertEqual(value[0, -1, -1].item(), cursor+rows*n-1)
                    cursor += rows*n

    def test_guard_against_numerical_or_layout_changes(self):
        x = torch.empty(1, 16, 4096, dtype=torch.bfloat16, device="meta")
        good = self.layer(4096)
        for layers in [(good,), (good, self.layer(12288)), (good, self.layer(4095)),
                       (good, self.layer(1024, 2048)), (good, self.layer(1024, bias=0))]:
            with self.assertRaises(ValueError):
                geometry(x, layers)
        for bad in (x.float(), x[:, :0], x.repeat(1, 3, 1)):
            with self.assertRaises(ValueError):
                geometry(bad, [good, self.layer(1024)])
