from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.controlled import require_ordered_verifier
from training.reuse.graphdraft import GraphDraft
from training.reuse.joint import history_groups
from training.reuse.narrow import Readout, history_variants, projection
from training.reuse.offpath import candidates


class TestHistoryReadout(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2007)
        self.head = torch.randn(3041, 8)
        self.order = torch.randperm(len(self.head))
        self.logits = torch.randn(100, len(self.head))
        self.tokens = torch.randint(0, len(self.head), (700,))
        self.start = 600

    def test_selection_matches_independent_sequential_replay_and_reset(self):
        for mode in ("verified", "longer", "rejected"):
            readout = Readout(self.head, self.order, 72, mode)
            readout.reset(self.logits[None, :1])
            i = 1
            for n in (1, 8, 12, 9, 11, 4, 3, 1, 12):
                rows = self.logits[i:i + n]
                rejected = torch.randn(12-n, len(self.head))
                readout.accept(rows, rejected)
                i += n
                last = self.start + i - 1
                readout.prefix(self.tokens[None], last)
                expected = candidates(
                    self.order[:72], self.tokens[last-511:last+1],
                    self.logits[:i].topk(16).indices, rejected.topk(16).indices, mode,
                )
                scores, ids, _ = readout.project(self.head[10:13])
                self.assertTrue(torch.equal(ids[scores[0].isfinite()].sort().values, expected))
                self.assertEqual(readout.audit()["rows"], len(expected))
                if mode in ("longer", "rejected"):
                    self.assertEqual(readout.audit()["capacity"], 72 + 512 + 48 * 16)
            readout.reset(self.logits[None, -1:])
            readout.prefix(self.tokens[None], 3)
            readout.project(self.head[:1])
            clean = torch.cat([self.order[:72], self.tokens[:4], self.logits[-1].topk(16).indices])
            self.assertTrue(torch.equal(readout.last_ids.unique(), clean.unique()))

    def test_graph_update_excludes_discarded_features_and_expires_after_one_round(self):
        short = Readout(self.head, self.order, 72, "rejected")
        collected = []
        draft = NS(short=short, collect=lambda out, n: collected.append(out.features[:n]))
        out = NS(logits=self.logits[None, :16], features=torch.arange(16))
        for n in (1, 15, 16):
            GraphDraft.update(draft, out, None, None, None, n, None)
            self.assertEqual(collected[-1].tolist(), list(range(n)))
            fork = short.extra[short.boundary:].reshape(16, 16)
            expected = out.logits[0, n:].topk(16).indices.sort().values
            self.assertTrue(torch.equal(fork[:16-n].sort().values, expected))
            self.assertTrue((fork[16-n:] == short.pad).all())
        for wrong in (self.logits[:16], self.logits[:12, :19], self.logits[0]):
            with self.assertRaises(ValueError):
                short.accept(self.logits[:1], wrong)

    def test_registered_widths_and_controls(self):
        setup = dict(history=True, joint=True, depth_sweep=False, node_sweep=False,
                     mtp=False, lengths=False, wide=False, vocabulary=False)
        args = NS(**setup)
        require_ordered_verifier(args)
        self.assertTrue(args.vocabulary and args.ordered and args.check_order)
        for key in ("vocabulary", "search_sweep", "depth_sweep", "mtp", "node_sweep", "joint"):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**setup, key: key != "joint"}))
        for key, policies in history_groups():
            table = history_variants(key)
            self.assertEqual(len(table), 8 if key in ("dspark", "dspine") else 0)
            self.assertEqual(len(policies), len(set(policies)))
            for policy, args in table.items():
                self.assertEqual(projection(key, policy), args)
                self.assertIn(policy, policies)
                self.assertIn(args[0], policies)
                self.assertNotIn("tree", policy)
