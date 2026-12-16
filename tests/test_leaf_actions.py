"""Compare separable action labels with direct edits and full suffix replay."""
import unittest

import torch

from training.reuse.leaf_actions import ADMIT, DROP, FEATURES, effects, offers, single_edit
from training.reuse.leaf_value import paths
from training.reuse.discount import rankings
from training.reuse.best import reference


def advance(tree, truth, room):
    path = ()
    for lane in truth:
        if path+(lane,) not in tree:
            break
        path += (lane,)
    return min(len(path)+1, room)


class LeafActions(unittest.TestCase):
    def test_each_ranking_builds_its_own_candidates(self):
        x = 3*torch.randn(20, 15, 16, 16, generator=torch.Generator().manual_seed(82))
        default = offers(x)
        for rule, logp in rankings(x).items():
            sample = offers(x, rule=rule)
            expected = reference(logp, 31)
            self.assertTrue(torch.equal(sample.tree.lane, expected.lane))
            self.assertTrue(torch.equal(sample.tree.parent, expected.parent))
            if rule != "original":
                self.assertFalse(torch.equal(sample.tree.parent, default.tree.parent))
            # Check the entropy at the root against normalized probabilities.
            root = sample.x[:, DROP, FEATURES.index("root_entropy")]
            p = logp[:, 0, 0].log_softmax(-1)
            torch.testing.assert_close(root, -(p.exp()*p).sum(-1))

    def test_all_exposed_replacements_agree_with_direct_tree_edit(self):
        torch.manual_seed(405)
        n, d = 24, 7
        act = offers(torch.randn(n, d, 16, 16))
        self.assertEqual(act.x.shape, (n, DROP+ADMIT, len(FEATURES)))
        trees = []
        labels = torch.full((n, d), -1, dtype=torch.long)
        for i in range(n):
            tree = [()]+paths(act.tree.lane[i].tolist(), act.tree.parent[i].tolist())
            trees.append(tree)
            if i%3 == 0:
                gold = tree[int(act.removed[i, 0])]
            elif i%3 == 1:
                gold = tree[int(act.parent[i, DROP])] + (int(act.lane[i, DROP]),)
            else:
                gold = tree[1]+(8,)
            labels[i, :len(gold)] = torch.tensor(gold)
        costs = [1+i/13 for i in range(n)]
        measured = torch.rand(n, DROP, ADMIT)+1
        observed = effects(act, labels, costs)
        with self.assertRaises(ValueError):
            observed.swaps(act)
        new, savings = observed.swaps(act, measured)
        feasible = act.feasible()
        baseline = [advance(set(t), labels[i].tolist(), n-i) for i, t in enumerate(trees)]
        self.assertEqual(baseline, observed.advance.tolist())
        def tail(i):
            cost = 0.
            while i < n:
                cost += costs[i]
                i += baseline[i]
            return cost
        for i, tree in enumerate(trees):
            for j, k in feasible[i].nonzero().tolist():
                candidate = tree[int(act.parent[i, DROP+k])] + (int(act.lane[i, DROP+k]),)
                retained = set(tree)
                retained.remove(tree[int(act.removed[i, j])])
                self.assertIn(candidate[:-1], retained)
                self.assertNotIn(candidate, tree)
                retained.add(candidate)
                step = advance(retained, labels[i].tolist(), n-i)
                self.assertEqual(step, int(new[i, j, k]))
                delta = tail(i)-float(measured[i, j, k])-tail(i+step)
                self.assertAlmostEqual(float(savings[i, j, k]), delta, places=9)
        self.assertTrue(torch.isnan(savings[~feasible]).all())
        self.assertTrue((new[~feasible] == 0).all())

    def test_no_future_data_in_offers_and_ties_are_reproducible(self):
        x = torch.zeros(10, 7, 16, 16)
        a = offers(x)
        x[6:] = torch.randn_like(x[6:])
        b = offers(x)
        for field in ("x", "valid", "depth", "parent", "lane", "removed"):
            self.assertTrue(torch.equal(getattr(a, field)[:6], getattr(b, field)[:6]))
        self.assertTrue((a.x[..., FEATURES.index("priority_gap")][:, DROP:] <= 0).all())
        gold = torch.full((10, 7), -1)
        e = effects(a, gold)
        step, saved = e.swaps(a)
        self.assertTrue((saved[a.feasible()] == 0).all())
        self.assertTrue((step[a.feasible()] == 1).all())

    def test_room_overrides_terminal_hit_and_immediate_cost_matters(self):
        a = offers(torch.zeros(1, 7, 16, 16))
        e = effects(a, torch.zeros(1, 7, dtype=torch.long))
        self.assertFalse(e.hit.any())
        self.assertAlmostEqual(single_edit([1, 1], [2., 1.], 0, 2, 3.5), -.5)
        self.assertAlmostEqual(single_edit([1, 1], [2., 1.], 0, 1, 1.5), .5)
        self.assertAlmostEqual(single_edit([1, 1], [2., 1.], 0, 1, 2.), 0.)
        with self.assertRaises(ValueError):
            single_edit([1], [1], 0, 2, 1)
        with self.assertRaises(ValueError):
            effects(a, torch.zeros(1, 7, dtype=torch.float32))
        with self.assertRaises(ValueError):
            e.swaps(a, torch.zeros(1, DROP, ADMIT))

    def test_anchor_path_and_next_child_cannot_be_swapped_against_each_other(self):
        torch.manual_seed(901)
        a = offers(torch.randn(43, 7, 16, 16))
        pairs = (a.valid[:, :DROP, None] & a.valid[:, None, DROP:] & ~a.feasible()).nonzero()
        self.assertGreater(len(pairs), 0)
        i, j, k = pairs[0].tolist()
        tree = [()]+paths(a.tree.lane[i].tolist(), a.tree.parent[i].tolist())
        gold = tree[int(a.removed[i, j])] + (int(a.lane[i, DROP+k]),)
        labels = torch.full((len(a.x), 7), -1)
        labels[i, :len(gold)] = torch.tensor(gold)
        e = effects(a, labels)
        self.assertTrue(e.hit[i, j] and e.hit[i, DROP+k])
        self.assertEqual(int(e.swaps(a)[0][i, j, k]), 0)
