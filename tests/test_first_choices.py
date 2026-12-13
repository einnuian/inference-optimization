"""Keep root count independent of node count and preserve the original search order."""
from unittest import TestCase

import torch

from test_compact import Frozen, TOY
from training.reuse.compact import Compact, CompactDraft
from training.reuse.copy_tree import accepted, paths
from training.reuse.first_choices import FIRST, choices, measure
from training.reuse.mtp_tree import Grid
from training.reuse.retrieval_probe import score
from training.reuse.width_probe import evaluate


class FirstChoicesTests(TestCase):
    def test_mandatory_alternatives_and_parent_order(self):
        torch.manual_seed(227)
        tokens = torch.arange(112).reshape(1, 7, 16)
        for scale in (0., 1., 7.):
            table = scale*torch.randn(1, 7, 16, 16)
            raw = Grid(tokens, table)
            top, sets = choices(raw)
            if not scale:
                self.assertEqual(top, list(range(16)))
            self.assertEqual(sets[0], paths(raw, 31))
            for k in FIRST:
                nodes = sets[k]
                self.assertEqual(len(set(nodes)), 31)
                self.assertEqual([p[0] for p in nodes if len(p) == 1], top[:k])
                seen = {()}
                for node in nodes:
                    self.assertIn(node[:-1], seen)
                    self.assertIn(node[0], top[:k])
                    seen.add(node)
                for truth in (list(nodes[13]), list(nodes[-1]), [200]):
                    details = measure(raw, truth)
                    for width in (15, 31):
                        self.assertEqual(details[f"tree{width}_first{k}"], accepted(nodes[:width], truth))
                    self.assertEqual(details["first_rank"], 0 if truth == [200] else top.index(truth[0])+1)

    @torch.inference_mode()
    def test_reproduce_the_unrestricted_replay(self):
        torch.manual_seed(502)
        model = Compact(TOY).eval()
        wrapper = CompactDraft(model, Frozen(), "fresh")
        frame = dict(memory=[torch.randn(23, TOY.target) for _ in TOY.taps],
                     previous=torch.tensor([2]), greedy=[4, 5, 7, 9])
        anchor = frame["previous"]
        hidden = model(model.memory(frame["memory"]), torch.tensor([23]), wrapper.embed(anchor))
        reference = score(wrapper, anchor, hidden, frame["greedy"])
        result = evaluate(model, wrapper, frame)
        self.assertEqual({k: result[k] for k in reference}, reference)
        self.assertLessEqual(result["roots15"], result["roots31"])

    def test_invalid_grid_or_horizon(self):
        grid = Grid(torch.zeros((1, 7, 16), dtype=torch.long), torch.zeros((1, 7, 16, 16)))
        with self.assertRaises(ValueError):
            choices(grid)
        for invalid in ([], [0]*8):
            with self.assertRaises(ValueError):
                measure(grid, invalid)
