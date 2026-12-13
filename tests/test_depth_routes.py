import unittest

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.adaptive_depth import AdaptiveDepth
from training.reuse.best import reference
from training.reuse.depth_routes import DEPTHS, WIDTHS, gains, replay, validate
from training.reuse.graphdraft import GraphTree
from training.reuse.tree_replay import best_first


class RouteTests(unittest.TestCase):
    def test_wide_reference_matches_independent_heap(self):
        torch.manual_seed(77)
        for depth in DEPTHS:
            grid = torch.randn(1, depth, 16, 16, dtype=torch.double).log_softmax(-1)
            tree = reference(grid, 63)
            paths = [tuple(tree.lane[0][m].tolist()) for m in tree.visible[0]]
            self.assertEqual(paths, best_first(grid[0].tolist(), 63))
            truth = paths[-1]+(51,)
            g = gains(paths, truth, depth)
            self.assertEqual(g[63], len(truth))
            self.assertEqual(list(g.values()), sorted(g.values()))
            self.assertLess(g[47], g[63])
            self.assertEqual(gains(paths, [25], depth), dict.fromkeys(WIDTHS, 1))
        with self.assertRaises(ValueError):
            reference(grid, 64)

    @torch.inference_mode()
    def test_replay_uses_causal_history_only(self):
        torch.manual_seed(210)
        net = Target(Toy().eval())
        weights = net.model, bridge(net.model)
        drafts = {d: GraphTree(weights, "dspine", k, net, 96) for d, k in DEPTHS.items()}
        adaptive = AdaptiveDepth(weights, net, 96, capture=False)
        tokens = torch.arange(22)[None]
        features = net(tokens[:, :-1]).hidden_states
        p, a = tokens[0, :13].tolist(), tokens[0, 13:].tolist()
        out = replay(drafts, adaptive, p, a, dict(enumerate(features)))
        self.assertEqual(len(out), len(DEPTHS)*len(WIDTHS)+1)
        self.assertTrue(all(sum(s) == len(a)-1 for s in out.values()))
        self.assertEqual(out["adaptive"], out["d15-w31"])
        # The final answer token can change the hit count, never the advance at the cap.
        other = replay(drafts, adaptive, p, a[:-1]+[a[-1]+1], dict(enumerate(features)))
        self.assertEqual(out, other)
        with self.assertRaises(ValueError):
            validate(dict(out, adaptive=[17]), 18)
        out["adaptive"].pop()
        with self.assertRaises(ValueError):
            validate(out, len(a))
