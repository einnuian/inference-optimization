from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.controlled import require_ordered_verifier
from training.reuse.fork import pack
from training.reuse.graphdraft import pattern_for
from training.reuse.joint import node_groups
from training.reuse.summarize import check
from training.reuse.tile_bench import tiles
from training.reuse.tree import MODES, segments


class TestNodeCount(unittest.TestCase):
    def test_shared_launch(self):
        for cap in (64, 128, 192, 1536, 2304):
            for rows in (8, 16, 32):
                for n in sorted({0, 1, 31, 58, 63, 64, cap-rows}):
                    if n+rows > cap:
                        continue
                    for end in ([n+j for j in range(rows)],
                                [n+(j+1).bit_length()-1 for j in range(rows)]):
                        keys = [(i, t) for i, pos in enumerate(end) for t in range(pos//64+1)]
                        self.assertEqual(sorted(tiles(n, end, cap)), keys)

    def test_order_and_capacity(self):
        torch.manual_seed(232)
        for width in (15, 31):
            mode = "tree-branch31-segments" if width == 31 else "tree-double-segments"
            tree = pack(torch.randn(4, 15, 16, 16), width, **MODES[mode])
            for j in range(4):
                self.assertEqual(tree.visible[j].size(0), width)
                for path in tree.visible[j]:
                    route = [0]+(path.nonzero().flatten()+1).tolist()
                    self.assertLessEqual(len(route), 16)
                    segments(route)
        config = NS(node_sweep=True, mtp=False, joint=True, wide=False, lengths=False)
        require_ordered_verifier(config)
        self.assertTrue(config.check_order and config.uniform_silu and config.uniform_norm)
        for k, group in node_groups():
            if k != "target":
                for p in group:
                    pattern_for(k, p, "cpu")
        config.mtp = True
        with self.assertRaises(ValueError):
            require_ordered_verifier(config)

    def test_larger_node_count_preserves_maximum_acceptance(self):
        event = dict(key="dspine", policy="graph-tree-best31-shared", count=17, ids=[1]*17,
                     rounds=1, seconds=1., accepted=15, events=[[31, 15, 16, 0]], reused=0)
        check(event, 128)
        with self.assertRaises(ValueError):
            check(dict(event, policy="graph-tree-double-segments"), 128)
        with self.assertRaises(ValueError):
            check(dict(event, accepted=16, events=[[31, 16, 16, 0]]), 128)
