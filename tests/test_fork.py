import itertools
import unittest

import torch

from training.reuse.fork import pack, paths, progress_on_reference
from training.reuse.tree_replay import best_first


def unpack(tree):
    out = [()]
    for j, parent in enumerate(tree.parent[0].tolist()):
        assert 0 <= parent <= j
        out.append(out[parent]+(int(tree.lane[0, j]),))
        assert len(out[-1]) == int(tree.depth[0, j])
        visible = tuple(tree.lane[0, tree.visible[0, j]].tolist())
        assert visible == out[-1]
    return out[1:]


class TestFork(unittest.TestCase):
    def test_agrees_with_direct_single_deviation_search(self):
        torch.manual_seed(9)
        s = torch.randn(1, 5, 3, 3)
        lp = s.log_softmax(-1)[0]
        def score(path):
            total = 0.
            previous = 0
            changes = []
            for i, tok in enumerate(path):
                v = lp[i, previous]
                total += float(v[tok])
                changes.append(int((v>v[tok]).sum()))
                previous = tok
            return total, changes
        options = [a for depth in range(1, 6) for a in itertools.product(range(3), repeat=depth)]
        self.assertEqual(best_first(lp.tolist(), 15), sorted(options, key=lambda a: -score(a)[0])[:15])
        for branches in [1, 2]:
            eligible = [a for a in options if sum(r > 0 for r in score(a)[1]) <= 1
                        and max(score(a)[1]) <= branches]
            got = unpack(pack(s, 15, alternatives=branches))
            self.assertEqual(len(set(got)), 15)
            self.assertEqual(got, sorted(eligible, key=lambda a: -score(a)[0])[:15])

    def test_zero_scores_ties_and_clipping(self):
        s = torch.zeros(1, 7, 4, 4)
        tree = pack(s, 15)
        got = unpack(tree)
        self.assertEqual(len(set(got)), 15)
        self.assertIn((1, 0, 0), got)
        for label in ([1, 0, 0, 0, 1, 0, 0], [0]*7, [-1]*7):
            kept = sum(t == tuple(label[:len(t)]) for t in got)
            for left in (1, 2, 7):
                v = progress_on_reference(tree, torch.tensor([label]), torch.tensor([left]))
                self.assertEqual(int(v), min(kept+1, left))

    def test_chain_and_rejoining_paths_remain_distinct(self):
        torch.manual_seed(21)
        s = torch.randn(4, 7, 3, 3)
        s[:, 1:] = s[:, 1:, :1].clone()
        tree = pack(s, 7, keep=7)
        lane, _, _ = paths(s)
        self.assertTrue(torch.equal(lane[:, 0], tree.lane))
        self.assertTrue(torch.equal(tree.depth[0], torch.arange(1, 8)))
        y = pack(s[:1], 28)
        self.assertEqual(len(set(unpack(y))), 28)
        cand = torch.arange(7*3).view(1, 7, 3)
        self.assertTrue(torch.equal(y.tokens(cand), (y.depth-1)*3+y.lane))

    def test_geometry(self):
        s = torch.randn(1, 2, 2, 2)
        with self.assertRaises(ValueError):
            pack(s, 7)
        with self.assertRaises(ValueError):
            pack(s, 2, keep=3)
        with self.assertRaises(ValueError):
            pack(s, 2, alternatives=2)
