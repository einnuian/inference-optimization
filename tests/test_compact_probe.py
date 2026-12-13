import unittest

import torch

try:
    from test_compact import TOY, Frozen
except ImportError:
    from .test_compact import TOY, Frozen
from training.reuse.compact import Compact, CompactDraft
from training.reuse.compact_probe import POLICIES, advance_by, proposals, replay, summarize
from training.reuse.mtp_tree import Grid
from training.reuse.ranking_probe import Capture, walk
from training.reuse.validation_sample import SIZE


class CompactProbeTests(unittest.TestCase):
    def test_bonus_correction_and_limit(self):
        c = torch.arange(112).view(1, 7, 16)
        scores = torch.zeros(1, 7, 16, 16)
        scores[..., 0] = 25.
        grid = Grid(c, scores)
        trees = proposals(grid, [3, 4, 5])
        chain = grid.chain()[0].tolist()
        for truth, expected in [([999], 1), (chain, 7), (chain + [555, 666], 8), (chain[:3] + [999, 888], 4)]:
            self.assertEqual(advance_by(chain, trees, truth), dict.fromkeys(POLICIES, expected))
        with self.assertRaises(ValueError):
            advance_by(chain, dict(trees, **{"31-branch": trees["31-t1"][:15]}), chain)
        with self.assertRaises(ValueError):
            walk(10, lambda x: {"policy": 9}, policies=("policy",), limit=8)

    def test_each_start_uses_only_the_recorded_past(self):
        torch.manual_seed(2)
        model, target = Compact(TOY), Frozen()
        prompt = [4, 1, 2, 3, 1, 4]
        answer = [7, 8, 1, 6, 4, 7, 1, 2, 10, 7, 5, 0]
        ids = torch.tensor([prompt+answer[:-1]])
        capture = Capture(target.model, {}, extra_layers=model.c.taps)
        capture(input_ids=ids)
        hidden = capture.finish(ids.size(1))
        seen = []
        class Inspect(CompactDraft):
            def propose(self, tokens, start):
                seen.append(start)
                self_outer.assertEqual(tokens.size(1), start+1)
                self_outer.assertEqual(self.committed, start)
                for i, x in zip(model.c.taps, self.raw):
                    self_outer.assertTrue(torch.equal(x, hidden[i+1][0, max(0, start-TOY.window):start]))
                return super().propose(tokens, start)
        self_outer = self
        paths = replay(Inspect(model, target, "fresh"), prompt, answer, hidden)
        self.assertEqual(sorted(set(seen)), seen)
        self.assertEqual(set(paths), set(POLICIES))
        self.assertEqual({sum(v) for v in paths.values()}, {len(answer)-1})
        self.assertTrue(all(not p for p in replay(Inspect(model, target, "fresh"), prompt,
                                                 answer[:1], hidden).values()))

    def test_paired_contrasts(self):
        inputs = [dict(group=i, prompt=i, conversation=i) for i in range(SIZE)]
        cases = [dict(prompt=i, length=3, stopped=True, answer="a"*64,
                      paths={p: [2] if p == "31-t1" else [1, 1] for p in POLICIES}) for i in range(SIZE)]
        result = summarize(cases, inputs)
        self.assertEqual(result["checks"]["31-t1"], SIZE)
        self.assertEqual(result["contrasts"][-1]["low"], 50.)
        self.assertEqual(result["contrasts"][-1]["fewer"], SIZE)
        cases[1]["paths"]["31-t1"] = [3]
        with self.assertRaises(ValueError):
            summarize(cases, inputs)
