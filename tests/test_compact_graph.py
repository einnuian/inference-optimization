from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.compact import Compact, CompactDraft, Config
from training.reuse.compact_graph import CapturedCompact, CapturedTree
from training.reuse.controlled import require_ordered_verifier
from training.reuse.graphdraft import pattern_for
from training.reuse.joint import check_adapters, mtp_groups
from training.reuse.mtp_tree import MTP_TREES
from training.reuse.tree import audit_tree


class FakeTarget:
    def __init__(self):
        self.emb = nn.Embedding(79, 16)
        self.head = nn.Linear(16, 79, bias=False)
        self.all_pos = torch.arange(256)
        self.storage = torch.empty(128, 16)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def make_cache(self):
        cache = NS(size=0)
        cache.get_seq_length = lambda: cache.size
        return cache

    def __call__(self, ids, pos, cache, *args, **kw):
        cache.size += ids.shape[1]
        x = self.emb(ids)
        return NS(logits=self.head(x), hidden_states=(None, x, -x))

    def verify_tree(self, ids, tree, cache, *, shared):
        assert shared
        out = self(ids, None, self.make_cache())
        # Force a path through the last physical row, then emit a new token.
        path = torch.nonzero(tree.visible[0, -1]).flatten()+1
        for j in path:
            p = tree.parent[0, j-1]
            out.logits[0, p, ids[0, j]] = 1e4
        return out


class TestStaticCompact(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        c = Config(target=16, vocab=79, taps=(0, 1), window=6, slots=7,
                   width=16, ffn=32, heads=2, layers=1, rank=8)
        self.model = Compact(c).eval()
        self.target = FakeTarget()
        self.tokens = torch.randint(0, 79, (1, 64))

    @torch.inference_mode()
    def test_history_shapes_and_padding(self):
        g = CapturedCompact(self.model, self.target, "graph-7")
        h = CompactDraft(self.model, self.target, "fresh")
        for n in [17, 2, 6, 1]:
            out = self.target(self.tokens[:, :n], None, self.target.make_cache())
            for d in [g, h]:
                d.begin(self.tokens, out, None, n)
            for m in (2, 8, 1):
                a = h.propose(self.tokens, n)[0].ids
                b = g.propose(self.tokens, n)[0].ids
                self.assertTrue(torch.equal(a, b))
                y = self.target(self.tokens[:, n:n+m], None, self.target.make_cache())
                for d in [g, h]:
                    d.collect(y, m)
                n += m
                torch.testing.assert_close(g.raw[0], self.target.emb(self.tokens[0, max(n-6, 0):n]))
            with self.assertRaises(ValueError):
                g.propose(self.tokens, n+1)
        with self.assertRaises(ValueError):
            g.capture()

    @torch.inference_mode()
    def test_shared_control(self):
        methods = {("compact", "graph-7"): (self.target, CapturedCompact(self.model, self.target, "graph-7"))}
        for policy in MTP_TREES:
            methods["compact", policy] = self.target, CapturedTree(self.model, self.target, policy)
            self.assertTrue(torch.equal(pattern_for("dspark", policy, "cpu"),
                                        pattern_for("dspark", "graph-7", "cpu")))
            self.assertIn(policy, dict(mtp_groups())["dspark"])
        checks = check_adapters(methods, [(str(k), self.tokens[:, :k]) for k in (2, 17)])
        self.assertEqual(len(checks), 2*len(MTP_TREES))
        for c in checks:
            if "recursive" in c["policy"]:
                self.assertEqual(c["matched"], 7)
        methods["compact", "graph-7"][1].model = None
        with self.assertRaises(ValueError):
            check_adapters(methods, [("bad", self.tokens[:, :4])])

    @torch.inference_mode()
    def test_recursive_tree_rollout(self):
        for policy in MTP_TREES:
            d = CapturedTree(self.model, self.target, policy)
            ids, events = d.generate_tree(self.target, self.tokens[:, :3], 39, set(), audit=True)
            self.assertEqual(len(ids), 39)
            self.assertGreater(len(events), 2)
            self.assertTrue(all(row[0] == MTP_TREES[policy][1] for row in events))
            audit_tree(events, ids, set(), 39)

    def test_reject_missing_arms(self):
        args = NS(mtp=True, joint=True, compact=None, wide=False, lengths=False)
        with self.assertRaises(ValueError):
            require_ordered_verifier(args)
        args.compact = "prefix"
        require_ordered_verifier(args)
        self.assertTrue(args.segments and args.check_order and args.uniform_silu and args.uniform_norm)
        with self.assertRaises(ValueError):
            CapturedCompact(self.model.train(), self.target, "graph-7")
