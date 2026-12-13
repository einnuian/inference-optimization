import unittest
from unittest.mock import patch

import torch

from test_compact import TOY, Compact, Frozen
from test_temperature import Target, Toy, bridge, build
from training.reuse.compact import CompactDraft
from training.reuse.graphdraft import GraphTree
from training.reuse.mtp_tree import Grid
from training.reuse.transfer_probe import (CAP, DEEP, DEPTH, DRAFTERS, candidates, check,
                                           digest, limits, replay, score)


class TransferProbeTests(unittest.TestCase):
    def test_fixed_width_limits_and_correction(self):
        scores = torch.zeros((1, 31, 16, 16))
        scores[..., 0] = 100.
        choices = torch.arange(31*16).reshape(1, 31, 16)
        truth = choices[0, :, 0].tolist()+[999]
        trees = candidates(Grid(choices, scores), [2, 5])
        self.assertEqual(score(trees, truth, 31), limits(31))
        self.assertEqual(set(score(trees, truth[:7], 31).values()), {7})
        self.assertEqual(set(score(trees, [999]+truth, 31).values()), {1})
        shorter = Grid(choices[:, :7], scores[:, :7])
        history = truth[4:7]+[71, 72, 73, 74]
        trees = candidates(shorter, history)
        gains = score(trees, truth[:7]+[71, 72, 73, 74, 75], 7)
        self.assertEqual(gains["original"], 8)
        self.assertEqual(gains["frontier"], 12)
        with self.assertRaises(ValueError):
            score(dict(trees, frontier=trees["frontier"][:30]), truth, 7)

    @torch.inference_mode()
    def test_past_only_and_progress_in_all_methods(self):
        torch.manual_seed(7)
        model = Toy().eval()
        net = Target(model)
        models = build()
        drafts = {"dspine-long": (net, GraphTree((model, bridge(model)), "dspine", DEEP, net)),
                  **{k: models[k, p] for k, p in DRAFTERS.items()}}
        frozen = Frozen()
        drafts["compact"] = frozen.model, CompactDraft(Compact(TOY), frozen, "fresh")
        prompt, answer = [1, 2, 3, 4, 1, 2, 3], [4, 8, 4, 7, 1, 2, 3, 4]
        paths = {}
        for name, (target, draft) in drafts.items():
            hidden = dict(enumerate(target(torch.tensor([prompt+answer[:-1]])).hidden_states))
            seen = []
            def inspect(grid, history):
                self.assertEqual(history, (prompt+answer)[:len(history)])
                seen.append(len(history))
                return candidates(grid, history)
            with patch("training.reuse.transfer_probe.candidates", side_effect=inspect):
                paths[name] = replay(name, draft, prompt, answer, hidden, CAP)
            self.assertEqual(sorted(set(seen)), seen)
            self.assertEqual(seen[0], len(prompt)+1)
            self.assertLess(seen[-1], len(prompt)+len(answer))
            self.assertEqual(set(paths[name]), set(limits(DEPTH[name])))
            self.assertTrue(all(sum(v) == len(answer)-1 for v in paths[name].values()))
        row = dict(index=2, prompt=digest(prompt), answer=digest(answer),
                   stopped=True, length=len(answer), paths=paths)
        check(row, 2, prompt, CAP)
        with self.assertRaises(ValueError):
            check(dict(row, stopped=False), 2, prompt, CAP)
        paths["dspark"]["branch"].append(1)
        with self.assertRaises(ValueError):
            check(row, 2, prompt, CAP)
