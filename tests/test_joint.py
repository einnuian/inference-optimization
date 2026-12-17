from types import SimpleNamespace
import unittest
import torch

from training.reuse.graphdraft import pattern_for
from training.reuse.joint import joint_groups, order_for
from training.reuse.static import Cursor
from training.reuse.tree import TreeQwen


class JointTest(unittest.TestCase):
    def test_interleaved_orders(self):
        groups = joint_groups()
        arms = [(k, p) for k, policies in groups for p in policies]
        self.assertEqual(len(arms), len(set(arms)))
        for name in ("mt-bench", "aime", "mbpp"):
            order = order_for(arms, name, 0)
            self.assertEqual(order, order_for(arms, name, 1)[::-1])
            self.assertCountEqual(order, arms)
            self.assertNotEqual(order, order_for(arms, name, 2))
        self.assertNotEqual(order_for(arms, "algebra", 0), order_for(arms, "code", 0))
        for k, p in arms:
            if p.startswith("graph-"):
                self.assertTrue(pattern_for(k, p, "cpu").any())
        with self.assertRaises(ValueError):
            order_for(arms*2, "a", 1)

    def test_tree_capture_detects_late_configuration_change(self):
        # The captured tree and chain must use exactly the same reduction kernels.
        stub = SimpleNamespace(capacity=48, all_pos=torch.arange(48), tree_graph=object(),
                               ordered=True, uniform_norm=True, uniform_silu=True,
                               captured_options=(True, False, False))
        tree = SimpleNamespace(depth=torch.ones((1, 15)), visible=torch.ones((1, 15, 15)))
        cache = Cursor()
        cache.size = 12
        with self.assertRaisesRegex(ValueError, "changed after tree capture"):
            TreeQwen.verify_tree(stub, torch.zeros(1, 16), tree, cache)
