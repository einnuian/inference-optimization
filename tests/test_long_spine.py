"""Full DSpine grids, matched cuts and cache updates through the bonus token."""
import unittest

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.best import audit
from training.reuse.graphdraft import LONG_SPINE, MID_SPINE, WIDE_SPINE, layout, pattern_for, prepare
from training.reuse.ranking_probe import walk
from training.reuse.tree import Proposal, audit_tree, follow


class DepthGraphs(unittest.TestCase):
    @torch.inference_mode()
    def test_wider_search_preserves_the_grid_and_every_prior_path(self):
        torch.manual_seed(377)
        model = Toy().eval()
        net = Target(model)
        net.capacity = 160
        net.all_pos = torch.arange(net.capacity)
        tokens = torch.randint(0, 41, (1, 126))
        for d, ref in [(23, "graph-tree-best31-d23-flex-shared"),
                       (31, "graph-tree-best31-d31-first31-flex-shared")]:
            modes = [ref] + [p for p, s in WIDE_SPINE.items() if s.depth == d]
            self.assertEqual(len(modes), 3)
            models = prepare((model, bridge(model)), "dspine", modes, net, capture=False)
            begin = 0
            for start in (42, 42+d+1, 42+d+2, 91):
                state = net(tokens[:, begin:start])
                last = None
                for width, g in zip((31, 47, 63), models.values(), strict=True):
                    self.assertEqual(g.width, d+1)
                    if begin:
                        g.collect(state, start-begin)
                    else:
                        g.begin(tokens, state, None, start)
                    block, _ = g.propose(tokens[:, :start+1], start)
                    cand, grid = g.refiner.last_grid
                    tree = audit(g.refiner.tree, grid.log_softmax(-1))
                    self.assertEqual(block.ids.shape, (1, width))
                    self.assertTrue(torch.equal(block.ids, tree.tokens(cand)))
                    if last:
                        a, b, c = last
                        self.assertTrue(torch.equal(a, cand))
                        self.assertTrue(torch.equal(b, grid))
                        self.assertTrue(torch.equal(c, block.ids[:, :c.size(1)]))
                    last = cand, grid, block.ids
                begin = start
            for g in models.values():
                g.collect(net(tokens[:, begin:begin+d+2]), d+2)
                with self.assertRaisesRegex(ValueError, "context"):
                    g.propose(tokens, begin+d+2)
        with self.assertRaises(ValueError):
            Proposal(bridge(model), "tree-best31-flex", depth=15, nodes=63)
        with self.assertRaises(ValueError):
            Proposal(bridge(model), "tree-best31-flex", nodes=64)
        for p in WIDE_SPINE:
            with self.assertRaises(ValueError):
                pattern_for("dspark", p, "cpu")

    @torch.inference_mode()
    def test_twenty_three_positions_do_not_compute_the_extra_eight(self):
        torch.manual_seed(37)
        net = Target(Toy().eval())
        drafts = prepare((net.model, bridge(net.model)), "dspine", MID_SPINE, net, capture=False)
        tokens = torch.randint(0, 41, (1, 73))
        for start in (48, 72):
            grids = []
            for policy, draft in drafts.items():
                self.assertEqual((draft.window, draft.width), (24, 24))
                if start == 48:
                    draft.begin(tokens, net(tokens[:, :start]), None, start)
                else:
                    draft.collect(net(tokens[:, 48:start]), 24)
                block, _ = draft.propose(tokens[:, :start+1], start)
                cand, scores = draft.refiner.last_grid
                grids.append(scores.clone())
                self.assertEqual(scores.shape, (1, 23, 16, 16))
                tree = audit(draft.refiner.tree, (scores/MID_SPINE[policy].divisor).log_softmax(-1))
                self.assertTrue(torch.equal(block.ids, tree.tokens(cand)))
            self.assertTrue(torch.equal(*grids))

    @torch.inference_mode()
    def test_same_forward_at_every_cut_and_after_long_commits(self):
        torch.manual_seed(420)
        model = Toy().eval()
        net = Target(model)
        net.capacity = 167
        net.all_pos = torch.arange(net.capacity)
        shared = model, bridge(model)
        graphs = prepare(shared, "dspine", LONG_SPINE, net, capture=False)
        self.assertEqual(len(graphs), 6)
        tokens = torch.randint(0, 41, (1, 136))
        previous = 0
        for start in (48, 80, 81, 105, 135):
            out = net(tokens[:, previous:start])
            common = None
            for p, g in graphs.items():
                if not previous:
                    g.begin(tokens, out, None, start)
                else:
                    g.collect(out, start-previous)
                block, used = g.propose(tokens[:, :start+1], start)
                self.assertFalse(used)
                spec = LONG_SPINE[p]
                cand, grid = g.refiner.last_grid
                self.assertEqual(grid.shape, (1, 31, 16, 16))
                self.assertEqual(g.refiner.divisor, spec.divisor)
                self.assertEqual(g.width, 32)
                self.assertEqual(g.cursor, start)
                self.assertEqual(block.ids.shape, (1, 31))
                if common is None:
                    common = cand.clone(), grid.clone()
                self.assertTrue(torch.equal(cand, common[0]))
                self.assertTrue(torch.equal(grid, common[1]))
                tree = audit(g.refiner.tree, (grid[:, :spec.depth]/spec.divisor).log_softmax(-1))
                self.assertTrue(torch.equal(tree.tokens(cand), block.ids))
                self.assertLessEqual(int(tree.depth.max()), spec.depth)
            # Compare incremental history with an independent prefill at this anchor.
            base = next(iter(graphs))
            g = prepare(shared, "dspine", [base], net, capture=False)[base]
            g.begin(tokens, net(tokens[:, :start]), None, start)
            g.propose(tokens[:, :start+1], start)
            torch.testing.assert_close(g.refiner.last_grid[1], common[1], rtol=3e-5, atol=3e-5)
            previous = start
        for g in graphs.values():
            g.collect(net(tokens[:, :1]), 1)
            with self.assertRaises(ValueError):
                g.propose(tokens, 136)

    def test_no_surplus_or_future_keys(self):
        mask = pattern_for("dspine", next(iter(LONG_SPINE)), "cpu")
        self.assertTrue(torch.equal(mask, torch.ones(32, 32, dtype=torch.bool).tril()))
        for n in range(1, 33):
            start = 32+n
            slot, view = layout(torch.arange(128), torch.tensor([32]), torch.tensor([n]), 96, mask)
            self.assertEqual(len(slot.unique()), 64)
            self.assertTrue((slot[n:32] >= 96).all())
            expected = torch.arange(96)[None] <= (start+torch.arange(32))[:, None]
            self.assertTrue(torch.equal(view, expected))
        with self.assertRaises(ValueError):
            pattern_for("dspark", next(iter(LONG_SPINE)), "cpu")
        with self.assertRaises(ValueError):
            Proposal(None, "tree-best", depth=23)

    def test_thirty_one_accepted_tokens_and_bonus(self):
        guesses = list(range(1, 32))
        parents = list(range(31))
        top = list(range(1, 33))
        rows, hits, emitted = follow(guesses, parents, top, {32}, 64)
        self.assertEqual((rows, hits, emitted), (list(range(32)), 31, top))
        audit_tree([[31, hits, 32, 0, guesses, top, parents]], [0]+top, {32}, 64)
        paths = walk(65, lambda _: {"long": 32}, policies=("long",), limit=32)
        self.assertEqual(paths, {"long": [32, 32]})
        with self.assertRaises(ValueError):
            walk(65, lambda _: {"short": 32}, policies=("short",))
