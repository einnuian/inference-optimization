"""A shared set of prefix vectors supplies the dense and cached score paths."""
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import TOY, Frozen
from training.reuse.compact import Compact, CompactDraft
from training.reuse.continuation import Continuation
from training.reuse.score_memory import ARMS, ScoreMemory
from training.reuse.score_probe import METHODS, METRICS, compare, score, summarize
from training.reuse.score_readout import CachedScores


class ScoreProbeTests(TestCase):
    def setUp(self):
        torch.manual_seed(710)
        self.target = Frozen().eval().double()
        models = {"compact": Compact(TOY), "compact-read": Continuation("same-row", TOY)}
        models.update({k: ScoreMemory(k, TOY) for k in ARMS})
        models["scores"].gate.weight.data.normal_()
        models["scores"].final.weight.data.uniform_(.1, 1.8)
        self.drafts = {k: CompactDraft(m.eval().double().requires_grad_(False), self.target, "fresh")
                       for k, m in models.items()}
        self.cache = CachedScores(models["scores"], self.target.head)
        self.hs = [torch.randn(TOY.window, TOY.target, dtype=torch.float64) for _ in range(3)]
        self.first = torch.tensor([4])

    def test_propose_before_scoring_each_prefix(self):
        for n in (1, 4, 3):
            hs = [f[:n] for f in self.hs]
            proposed, drift = compare(self.drafts, self.cache, hs, self.first)
            self.assertEqual(proposed["scores"], proposed["cached"])
            self.assertEqual(drift["shared31"], 31)
            self.assertLess(drift["max_error"], 2e-12)
            for key in METHODS:
                for length in (1, 5, 7):
                    gold = proposed[key][0][:length]
                    record = score(proposed, gold)
                    self.assertEqual(record[key+"_chain"], length)
                    self.assertEqual(len(record), len(METHODS)*len(METRICS))
            with self.assertRaises(ValueError):
                score(proposed, [])

    def test_missing_arm_or_invalid_groups(self):
        other = dict(self.drafts)
        del other["original"]
        with self.assertRaises(ValueError):
            compare(other, self.cache, self.hs, self.first)
        proposed, _ = compare(self.drafts, self.cache, self.hs, self.first)
        record = dict(score(proposed, [3, 4]), panel="selection", case=1, eligible=2)
        with patch("training.reuse.score_probe.COUNTS", {"selection": 1}), \
                patch("training.reuse.score_probe.POSSIBLE", {"selection": 2}):
            self.assertEqual(summarize([record])["selection"]["cached_chain"], record["cached_chain"])
            for rows in ([record, record], [dict(record, case=2)], [dict(record, cached_chain=3)]):
                with self.assertRaises(ValueError):
                    summarize(rows)
