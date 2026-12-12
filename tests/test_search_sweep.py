import itertools
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.best import audit
from training.reuse.controlled import require_ordered_verifier
from training.reuse.decode import decode_head
from training.reuse.graphdraft import pattern_for
from training.reuse.joint import search_groups
from training.reuse.mtp_tree import BEST_TREES, MarkovTree, TREE_SHAPES
from training.reuse.search_replay import movement
from training.reuse.summarize import check
from training.reuse.tree import accepted_view, contiguous_pair, copy_segments


class SearchSweep(unittest.TestCase):
    def test_arbitrary_paths_use_unchanged_rows_or_a_safe_fallback(self):
        initial = torch.arange(64).reshape(1, 1, 32, 2)
        for choice in itertools.product((False, True), repeat=10):
            rows = [0]+[j for j, chosen in enumerate(choice, 1) if chosen]
            gaps = sum(b != a+1 for a,b in zip(rows, rows[1:]))
            result = contiguous_pair(rows)
            self.assertEqual(result is None, gaps > 1)
            if result is not None:
                actual = initial.clone()
                copy_segments(actual, 3, result)
                self.assertTrue(torch.equal(actual[..., 3:3+len(rows), :],
                                            initial.index_select(-2, torch.tensor(rows)+3)))
                self.assertEqual(accepted_view(torch.arange(32)[None], result).tolist(), [rows])
        for bad in ([], [2], [0, 5, 4], [0, 2, 2], [0, 1, 0]):
            with self.assertRaises(ValueError):
                contiguous_pair(bad)

    def test_search_finds_the_same_dense_chain_and_correct_parents(self):
        torch.manual_seed(13)
        embed = nn.Embedding(64, 8)
        out = nn.Linear(8, 64, bias=False)
        head = NS(markov_head_type="vanilla", markov_w1=embed, markov_w2=out,
                  compute_step_bias=lambda x, h: out(embed(x)))
        base = torch.randn(2, 15, 64)
        anchor = torch.tensor([21, 34])
        group = dict(search_groups())
        for key, policies in group.items():
            self.assertEqual(len(set(policies)), len(policies))
            for policy in policies:
                if policy.startswith("graph-"):
                    pattern_for(key, policy, "cpu")
        for p, (mode, width, depth) in BEST_TREES.items():
            self.assertIn(p, group["dspark"])
            self.assertIn("graph-"+str(depth), group["dspark"])
            selector = MarkovTree(mode, width)
            ids = selector.select(head, base[:, :depth], anchor)
            dense = decode_head(NS(markov_head=head), base[:, :depth], anchor)
            self.assertTrue(torch.equal(dense, selector.grid.chain()))
            audit(selector.tree, selector.grid.scores.log_softmax(-1))
            self.assertEqual(ids.shape, (2, width))

    def test_width_and_depth_limits_in_the_exported_record(self):
        for policy, (_, nodes, depth) in TREE_SHAPES.items():
            row = dict(key="dspark", policy=policy, count=depth+2, ids=[1]*(depth+2),
                       rounds=1, seconds=1., accepted=depth, events=[[nodes, depth, depth+1, 0]], reused=0)
            check(row, 128)
            with self.assertRaises(ValueError):
                check(dict(row, events=[[nodes+1, depth, depth+1, 0]]), 128)
            with self.assertRaises(ValueError):
                check(dict(row, accepted=depth+1, events=[[nodes, depth+1, depth+1, 0]]), 128)
        check(dict(row, policy="graph-tree-best31-flex-shared", key="dspine"), 128)

    def test_lookup_count_and_order_gate(self):
        torch.manual_seed(33)
        x = torch.randn(80, 11, 16, 16)
        r = movement(x, torch.randint(-1, 16, (80, 11)), 31)
        self.assertEqual(r["in_place"]+r["one_copy"]+r["gather"], r["rounds"]-1)
        self.assertGreater(r["baseline_rows"], r["copied"])
        args = NS(search_sweep=True, joint=True, depth_sweep=False, node_sweep=False, mtp=False,
                  vocabulary=False, lengths=False, wide=False)
        require_ordered_verifier(args)
        self.assertTrue(args.check_order and args.segments and args.uniform_norm and args.uniform_silu)
        for flag in ("joint", "mtp", "node_sweep", "depth_sweep", "vocabulary"):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**vars(args), flag: flag!="joint"}))
