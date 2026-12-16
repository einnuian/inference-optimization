"""Check all five widths against a separate fixed tree after arbitrary switches."""
import unittest
import torch

from test_temperature import Target, Toy, bridge
from training.reuse.width_switch import DEEP, WIDTHS, Switch, options, qualify
from training.reuse.graphdraft import GraphTree


class SwitchTests(unittest.TestCase):
    def test_sizes(self):
        for n in (1,2):
            self.assertEqual(options(n), WIDTHS)
        for n in (3,4):
            self.assertEqual(options(n), (8,16,32))
        for n in (0,5,False):
            with self.assertRaises(ValueError):
                options(n)

    @torch.inference_mode()
    def test_interleaved(self):
        torch.manual_seed(4301)
        model = Toy().eval()
        net = Target(model)
        parts = (model, bridge(model))
        flex = Switch(parts, net, 224, capture=False)
        fixed = GraphTree(parts, "dspine", "graph-tree-best63-d31-flex-shared", net, 224)
        self.assertEqual(len({id(x.bank) for x in flex.graphs.values()}), 1)
        self.assertIsNot(fixed.bank, flex.graphs[8].bank)
        tokens = torch.randint(0, 41, (1, 220))
        prefill = net(tokens[:, :45])
        self.assertEqual(qualify(flex, tokens, prefill, None, 45), list(WIDTHS))
        fixed.begin(tokens, prefill, None, 45)
        flex.begin(tokens, prefill, None, 45)
        with self.assertRaises(ValueError):
            flex.propose(tokens, 45)
        prev = 45
        for start, width in [(45,8), (52,32), (84,16), (89,64), (119,48), (120,8), (126,32)]:
            if start != prev:
                y = net(tokens[:, prev:start])
                fixed.collect(y, start-prev)
                flex.slices.append(fixed.slices[-1].clone())
            flex.width = width
            short, _ = flex.propose(tokens, start)
            full, _ = fixed.propose(tokens, start)
            self.assertTrue(torch.equal(short.ids, full.ids[:, :width-1]))
            self.assertTrue(torch.equal(fixed.refiner.last_grid[1], flex.refiner.last_grid[1]))
            self.assertEqual(flex.cursor, start)
            prev = start
        self.assertEqual(flex.graphs[32].policy, "graph-tree-best31-flex-shared")
        # A different request reuses the cache owner only after prefill resets it.
        tokens = torch.randint(0, 41, (1, 120))
        out = net(tokens[:, :17])
        flex.begin(tokens, out, None, 17)
        flex.width = 32
        block, _ = flex.propose(tokens, 17)
        clean = GraphTree(parts, "dspine", DEEP, net, 224)
        clean.begin(tokens, out, None, 17)
        self.assertTrue(torch.equal(block.ids, clean.propose(tokens, 17)[0].ids))
