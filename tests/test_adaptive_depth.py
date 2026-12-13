import unittest
import torch

from test_temperature import Target, Toy, bridge
from training.reuse.adaptive_depth import AdaptiveDepth, LONG, SHORT, choose, schedule
from training.reuse.best import audit
from training.reuse.graphdraft import GraphTree


class AdaptiveDepthTests(unittest.TestCase):
    def test_previous_advance_and_terminal_step(self):
        self.assertEqual(schedule([16, 24, 16, 15, 9, 1]), [15, 23, 23, 23, 15, 15])
        self.assertEqual(schedule([]), [])
        for v in (0, -1, 25, True, 1.1):
            with self.assertRaises(ValueError):
                choose(v)
        for route in ([17], [1, 18], [16, 25], [16, 23, 0]):
            with self.assertRaises(ValueError):
                schedule(route)

    @torch.inference_mode()
    def test_alternating_and_reset_with_shared_bank(self):
        torch.manual_seed(805)
        net = Target(Toy().eval())
        parts = net.model, bridge(net.model)
        cap = 189
        draft = AdaptiveDepth(parts, net, cap, capture=False)
        self.assertIs(draft.small.bank, draft.large.bank)
        self.assertIs(draft.small.model, draft.large.model)
        self.assertEqual((draft.small.width, draft.large.width), (16, 24))
        for n in (42, 7, 16):
            tokens = torch.randint(0, 41, (1, cap))
            tokens[0, n] = 6
            draft.begin(tokens, net(tokens[:, :n]), None, n)
            lengths = [16, 24, 2, 1, 16, 15, 16, 19, 1]
            start = n
            for k, d in enumerate(schedule(lengths)):
                if k:
                    prev = lengths[k-1]
                    draft.collect(net(tokens[:, start:start+prev]), prev)
                    start += prev
                seq = tokens[:, :start+1]
                got, used = draft.propose(seq, start)
                self.assertFalse(used)
                self.assertEqual(draft.depths[-1], d)
                self.assertEqual(draft.cursor, start)
                self.assertEqual(got.ids.shape, (1, 31))
                cand, scores = draft.refiner.last_grid
                self.assertEqual(scores.shape[1], d)
                tree = audit(draft.refiner.tree, scores.log_softmax(-1))
                self.assertTrue(torch.equal(got.ids, tree.tokens(cand)))
                clean = GraphTree(parts, "dspine", SHORT if d == 15 else LONG, net, cap)
                clean.begin(seq, net(tokens[:, :start]), None, start)
                direct, _ = clean.propose(seq, start)
                self.assertTrue(torch.equal(got.ids, direct.ids))
                for pairs in zip(draft.large.bank, clean.bank):
                    for live, full in zip(*pairs):
                        torch.testing.assert_close(live[:, :, :start], full[:, :, :start],
                                                   rtol=5e-5, atol=5e-5)
            self.assertEqual(draft.depths, schedule(lengths))
            with self.assertRaises(ValueError):
                draft.propose(tokens, start+1)

    @torch.inference_mode()
    def test_oversized_context_after_short_step(self):
        net = Target(Toy().eval())
        g = AdaptiveDepth((net.model, bridge(net.model)), net, 112, capture=False)
        x = torch.arange(40)[None]
        g.begin(x, net(x[:, :7]), None, 7)
        g.propose(x, 7)
        g.collect(net(x[:, 7:24]), 17)
        with self.assertRaisesRegex(ValueError, "Missing states"):
            g.propose(x, 24)
