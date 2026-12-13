"""Verify path scoring, greedy progress, and the exact windows visible to each proposal."""
import math
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import TOY, Compact, Frozen
from test_temperature import Target, Toy, bridge, build
from training.reuse.adaptive_depth import LONG
from training.reuse.best import reference
from training.reuse.compact import CompactDraft
from training.reuse.discount import DEPTHS, RULES, paths, rankings, score
from training.reuse.graphdraft import GraphTree
from training.reuse.history_benchmark import explicit
from training.reuse.mtp_tree import Grid
from training.reuse.transfer_probe import CAP, DEEP, DRAFTERS, check, digest, replay


class TestDiscount(TestCase):
    def test_probability_and_potential_are_separate(self):
        x = torch.zeros(2, 7, 16, 16)
        x[0, :, :, 4] = 100
        y = rankings(x)
        self.assertEqual(tuple(y), RULES)
        for k in RULES:
            self.assertTrue((y[k] <= 0).all())
            self.assertTrue(torch.equal(x.argmax(-1), y[k].argmax(-1)))
        self.assertAlmostEqual(float(y["fixed"][1, 0, 0].exp().sum()), math.exp(-.25), places=6)
        self.assertAlmostEqual(float(y["confidence"][0, 0, 0, 4]), -.02, places=6)
        self.assertAlmostEqual(float(y["confidence"][1, 0, 0].logsumexp(0)),
                               -.02-.30*math.sqrt(15/16), places=5)
        for bad in (x[..., :15], x[:, :6], x * float("nan")):
            with self.assertRaises(ValueError):
                rankings(bad)

    def test_fixed_rule_only_compares_paths_of_different_lengths(self):
        # After taking token zero at the anchor, the next choice is between
        # the almost certain child and a slightly less probable anchor token.
        x = torch.full((1, 7, 16, 16), -100.)
        x[..., 0] = 0.
        x[:, 0, :, 1] = -.1
        y = rankings(x)
        self.assertEqual(reference(y["original"], 2).parent.tolist(), [[0, 1]])
        self.assertEqual(reference(y["fixed"], 2).parent.tolist(), [[0, 0]])
        self.assertEqual(reference(y["confidence"], 2).parent.tolist(), [[0, 1]])

    def test_batched_paths_match_separate_rankings(self):
        torch.manual_seed(8)
        for d in (7, 11, 15, 23, 31):
            grid = Grid(torch.arange(d*16).reshape(1, d, 16), torch.randn(1, d, 16, 16))
            proposals = paths(grid)
            for name, p in rankings(grid.scores).items():
                tree = reference(p, 31)
                self.assertEqual(proposals[name], explicit(tree.tokens(grid.candidates), tree))
            truth = list(proposals["chain"])+[999]
            self.assertEqual(score(proposals, truth, d)["chain"], d+1)
            self.assertEqual(set(score(proposals, [999], d).values()), {1})
            self.assertEqual(set(score(proposals, truth[:1], d).values()), {1})
            with self.assertRaises(ValueError):
                score(dict(proposals, fixed=proposals["fixed"][:-1]), truth, d)
            with self.assertRaises(ValueError):
                score(dict(proposals, chain=()), truth, d)

    @torch.inference_mode()
    def test_own_rounds_share_the_same_output(self):
        torch.manual_seed(7)
        model = Toy().eval()
        net = Target(model)
        models = build()
        drafts = {k: models[k, p] for k, p in DRAFTERS.items()}
        for name, policy in (("dspine-long", DEEP), ("dspine-23", LONG)):
            drafts[name] = net, GraphTree((model, bridge(model)), "dspine", policy, net)
        frozen = Frozen()
        drafts["compact"] = frozen.model, CompactDraft(Compact(TOY), frozen, "fresh")
        prompt, answer = [1, 2, 3, 4, 1, 2, 3], [4, 8, 4, 7, 1, 2, 3, 4]
        trajectories = {}
        for name, (target, draft) in drafts.items():
            hidden = dict(enumerate(target(torch.tensor([prompt+answer[:-1]])).hidden_states))
            observed = []
            def inspect(grid):
                observed.append(grid.scores.size(1))
                return paths(grid)
            with patch("training.reuse.discount.paths", side_effect=inspect):
                trajectories[name] = replay(name, draft, prompt, answer, hidden, CAP, ranking=True)
            self.assertEqual(set(observed), {DEPTHS[name]})
        row = dict(index=0, prompt=digest(prompt), answer=digest(answer),
                   stopped=True, length=len(answer), paths=trajectories)
        check(row, 0, prompt, CAP, ranking=True)
        with self.assertRaises(ValueError):
            check(row, 0, prompt, CAP)
        del trajectories["dspine-23"]["confidence"]
        with self.assertRaises(ValueError):
            check(row, 0, prompt, CAP, ranking=True)
