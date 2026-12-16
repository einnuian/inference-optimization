"""Exercise the historical divergence analysis using small, exact CPU examples."""
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.decode import Block
from training.reuse.fork import Packed
from training.reuse.quality_cases import NATIVE, describe, first, scores, split_points
from training.reuse.quality_panel import extensions, logged
from training.reuse.quality_path import controlled_prefix, exact, forced_path
from training.reuse.quality_score import decisions, forced
from training.reuse.static import Cursor
from training.reuse.tree import TreeQwen


class Sum:
    """Causal integer sums expose an incorrect sibling or a stale cache row."""
    make_cache = Cursor
    commit = TreeQwen.commit

    def __init__(self, leak=False):
        self.capacity = 128
        self.all_pos = torch.arange(self.capacity)
        self.storage = torch.zeros((1, 2, 1, 1, self.capacity, 1), dtype=torch.long)
        self.leak = leak

    def step(self, x, mask, start):
        values = self.storage[0, 0, 0, 0, :, 0]
        values[start:start+x.shape[1]].copy_(x[0])
        sums = (mask.long() @ x[0])+values[:start].sum()
        logits = -torch.abs(sums[:, None] % 47 - torch.arange(47)).float()
        return NS(logits=logits[None], hidden_states=(x[:, :, None], sums[None, :, None]))

    def __call__(self, ids, pos, cache, *args, **kwargs):
        n = ids.size(1)
        out = self.step(ids, torch.ones(n, n, dtype=torch.bool).tril(), cache.size)
        cache.size += n
        return out

    def verify_tree(self, ids, tree, cache, shared):
        mask = torch.zeros(32, 32, dtype=torch.bool)
        mask[:, 0] = True
        mask[1:, 1:] = tree.visible[0]
        if self.leak:
            mask[0, -1] = True
        return self.step(ids, mask, cache.size)


class Draft:
    model = NS(target_layer_ids=(0,))

    def begin(self, tokens, y, positions, n):
        self.slices = []

    def propose(self, tokens, start):
        p = torch.arange(31)//2
        visible = torch.eye(31, dtype=torch.bool)
        for j in range(len(p)):
            if p[j]:
                visible[j] |= visible[p[j]-1]
        tree = Packed(torch.zeros_like(p[None]), visible.sum(-1)[None], visible[None], p[None])
        self.refiner = NS(tree=tree)
        return Block(torch.arange(1, 32)[None], None), False


class TestQualityPanel(unittest.TestCase):
    def test_two_forks_and_their_controls(self):
        values = dict(a=[8, 9, 1, 2, 3, 4], b=[8, 9, 1, 2, 9], c=[8, 9, 2, 1])
        cases = list(split_points(values))
        self.assertEqual([c["offset"] for c in cases], [2, 4, 1, 3])
        self.assertEqual(cases[1]["reached"], dict(a=3, b=9))
        self.assertEqual(list(split_points(dict(a=values["a"], b=values["a"])))[0]["kind"], "identical")
        self.assertEqual(first([1, 2], [1, 2, 3]), 2)
        with self.assertRaises(ValueError):
            list(split_points(dict(a=[1, 2], b=[1, 2, 3])))

    def test_all_rows_and_controlled_sibling_error(self):
        tokens = [4, 2, 5, 11, 1, 2, 4, 5, 13, 15]
        self.assertEqual(forced_path(tokens[1:], list(range(1, 32)), [i//2 for i in range(31)]),
                         [0, 2, 5, 11])
        good = controlled_prefix(Sum(), Draft(), [1, 2], tokens)
        self.assertTrue(exact(good))
        self.assertGreater(good["rounds"], 1)
        self.assertGreater(good["altered_tokens"], 0)
        leak = controlled_prefix(Sum(True), Draft(), [1, 2], tokens)
        self.assertFalse(exact(leak))
        self.assertFalse(leak["unchanged_after_sibling_edit"])
        self.assertLess(leak["linear_rows_equal"], 32)
        self.assertLess(leak["logits_equal"], len(tokens))

    def test_tied_and_untied_scores(self):
        self.assertEqual(scores([(-1., 2), (-1., 4)], 4)["chosen"], 4)
        self.assertEqual(describe(torch.tensor([1., 2., 4., 4., 3.]))["gap"], 0.)
        self.assertAlmostEqual(describe(torch.tensor([0., 3., 1., 0., 4.]))["gap"], 1., places=5)
        with self.assertRaises(ValueError):
            scores([(-2., 3), (-1., 4)], 3)
        with self.assertRaises(ValueError):
            scores([(float("nan"), 3), (-1., 4)])

    def test_native_alignment(self):
        meta = dict(prompt_tokens=2, completion_tokens=1, output_top_logprobs=[[(-1., 2), (-2., 3)]])
        engine = NS(generate=lambda **kw: dict(output_ids=[2], meta_info=meta))
        self.assertEqual(logged(engine, [5, 6], 1, [11])[0], [2])
        meta["cached_tokens"] = 1
        with self.assertRaises(ValueError):
            logged(engine, [5, 6], 1, [11])
        local = dict(controlled=dict(serial=1, tree=2), transformers=dict(fresh=3, cached=4))
        rows = dict(controlled=[local], fp32=[5])
        for k, ok in zip(NATIVE, (True, False)):
            rows[k] = [dict(fresh=6, cached=7, repeat=dict(unchanged=ok))]
        self.assertIn(NATIVE[0]+"-natural", decisions(rows, 0))
        self.assertNotIn(NATIVE[1]+"-natural", decisions(rows, 0))
        rows[NATIVE[0]][0]["cached"] = None
        self.assertNotIn(NATIVE[0]+"-natural", decisions(rows, 0))

    def test_interventions_are_separate_from_natural_generation(self):
        case = dict(question=4187, kind="fork", reached=dict(a=5, b=6), index=0, history=[7, 8], offset=2)
        data = dict(cases=[case], inputs=[[22, 13]], cap=7, eos=[11])
        def continuation(ids, room):
            self.assertEqual(ids[:4], [22, 13, 7, 8])
            self.assertEqual(room, 4)
            return [ids[-1], 11]
        by_token = extensions(data, case, continuation)
        rows = {k: [dict(forced=by_token)] for k in NATIVE}
        rows["controlled"] = [dict(forced={k: by_token for k in ("serial", "tree", "transformers")})]
        reports, ok = forced(data, rows, 0, lambda i, ids: ids[-2] == 6)
        self.assertTrue(ok)
        self.assertEqual(len(reports), 10)
        self.assertEqual(sum(x["outcome"] for x in reports), 5)
        by_token["6"][0] = 17
        with self.assertRaises(ValueError):
            forced(data, rows, 0, lambda i, ids: True)
