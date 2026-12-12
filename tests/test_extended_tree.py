from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.controlled import require_ordered_verifier
from training.reuse.decode import decode_head
from training.reuse.graphdraft import pattern_for
from training.reuse.joint import check_adapters, depth_groups
from training.reuse.mtp_tree import EXTENDED_TREES, MarkovTree


class ExtensionTiming(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        torch.set_num_threads(1)
        emb = nn.Embedding(64, 8)
        out = nn.Linear(8, 64, bias=False)
        head = NS(markov_head_type="vanilla", markov_w1=emb, markov_w2=out,
                  compute_step_bias=lambda x, h: out(emb(x)))
        self.model = NS(markov_head=head)
        self.base = torch.randn(1, 15, 64)
        self.anchor = torch.tensor([2])

    def test_match_all_depths_and_both_tree_widths(self):
        arms = [(k, p) for k, ps in depth_groups() for p in ps]
        self.assertEqual(len(arms), len(set(arms)))
        for k, p in arms:
            if p.startswith("graph-"):
                pattern_for(k, p, "cpu")
        self.assertEqual(len(EXTENDED_TREES), 6)
        for p, (mode, width, depth) in EXTENDED_TREES.items():
            self.assertIn(("dspark", p), arms)
            self.assertIn(("dspark", f"graph-{depth}"), arms)
            mask = pattern_for("dspark", p, "cpu")
            self.assertTrue(torch.equal(mask, pattern_for("dspark", f"graph-{depth}", "cpu")))
            self.assertFalse(mask[:7, 7:].any())
            self.assertTrue(mask[:, :7].all())
            with self.assertRaises(ValueError):
                pattern_for("compact", p, "cpu")
            adapter = MarkovTree(mode, width)
            base = self.base[:, :depth]
            chosen = adapter.select(self.model.markov_head, base, self.anchor)
            self.assertEqual(chosen.shape, (1, width))
            self.assertTrue(torch.equal(adapter.grid.chain(), decode_head(self.model, base, self.anchor)))
            self.assertTrue((adapter.tree.visible.sum(-1) == adapter.tree.depth).all())
            self.assertTrue((adapter.tree.depth <= depth).all())
            self.assertTrue((adapter.tree.parent <= torch.arange(width)).all())

    def test_matching_control_is_required(self):
        def target(*a, **kw):
            return NS(logits=torch.tensor([[[0., 1., 2.]]]))
        target.all_pos = torch.arange(100)
        target.make_cache = lambda: None
        warm = [("case", torch.ones(1, 5, dtype=torch.long))]
        for p, (mode, width, depth) in EXTENDED_TREES.items():
            base = self.base[:, :depth]
            refiner = MarkovTree(mode, width)
            ids = refiner.select(self.model.markov_head, base, self.anchor)
            dense = decode_head(self.model, base, self.anchor)
            def adapter(result):
                return NS(model=self.model, refiner=refiner, begin=lambda *a: None,
                          propose=lambda *a: (NS(ids=result), False))
            key = ("dspark", f"graph-{depth}")
            methods = {("dspark", p): (target, adapter(ids)), key: (target, adapter(dense))}
            log, = check_adapters(methods, warm)
            self.assertEqual((log["matched"], log["total"]), (depth, depth))
            for bad in (dense[:, :-1], dense+1):
                methods[key] = target, adapter(bad)
                with self.assertRaises(ValueError):
                    check_adapters(methods, warm)

    def test_require_joint_and_ordered_verification(self):
        args = NS(depth_sweep=True, node_sweep=False, mtp=False, joint=True,
                  lengths=False, wide=False)
        require_ordered_verifier(args)
        self.assertTrue(args.segments and args.ordered and args.check_order
                        and args.uniform_norm and args.uniform_silu)
        for key in ("joint", "node_sweep", "mtp"):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**vars(args), key: key != "joint"}))
