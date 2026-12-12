import itertools
import math
import unittest

import torch

from training.reuse.fork import pack
from training.reuse.frontier import certificate, refine
from training.reuse.tree_replay import best_first


def paths(tree, i):
    result = [()]
    for j, parent in enumerate(tree.parent[i].tolist()):
        assert 0 <= parent <= j
        path = result[parent] + (int(tree.lane[i, j]),)
        assert len(path) == int(tree.depth[i, j])
        assert tuple(tree.lane[i][tree.visible[i, j]].tolist()) == path
        assert path not in result
        result.append(path)
    return set(result[1:])


def weight(path, logp):
    return math.exp(sum(logp[i][prev][curr]
                        for i, (prev, curr) in enumerate(zip((0,)+path, path))))


class TestFrontier(unittest.TestCase):
    def test_repair_and_bound_against_exhaustive_search(self):
        torch.manual_seed(3448)
        for d, k, r in [(1, 3, 2), (4, 2, 8), (5, 3, 13), (4, 5, 8)]:
            scores = torch.randn(8, d, k, k)
            logp = scores.double().log_softmax(-1)
            all_paths = [p for x in range(1, d+1) for p in itertools.product(range(k), repeat=x)]
            target = []
            for table in logp.tolist():
                vals = sorted([weight(p, table) for p in all_paths], reverse=True)
                target.append(sum(vals[:r]))
            tree = pack(scores, r)
            before = None
            for step in range(d+1):
                cert = certificate(tree, logp)
                for i, table in enumerate(logp.tolist()):
                    own = paths(tree, i)
                    mass = sum(weight(p, table) for p in own)
                    max_absent = max([weight(p, table) for p in all_paths if p not in own], default=0)
                    self.assertAlmostEqual(mass, float(cert.mass[i]), places=10)
                    self.assertAlmostEqual(max_absent, math.exp(float(cert.omitted[i])), places=10)
                    self.assertEqual(bool(cert.optimal()[i]), abs(target[i]-mass) < 1e-10)
                    self.assertGreaterEqual(float(cert.upper[i])+1e-12, target[i]-mass)
                    if step == d:
                        self.assertAlmostEqual(mass, target[i])
                if before is not None:
                    self.assertTrue((cert.mass >= before-1e-6).all())
                before = cert.mass
                tree = refine(tree, scores)

    def test_saturated_and_tied_scores_keep_ancestors(self):
        for a in (0., 1e4):
            scores = torch.zeros(3, 7, 4, 4)
            scores[:, :, :, 1] = a
            tree = pack(scores, 15)
            for _ in range(7):
                tree = refine(tree, scores)
                for i in range(3):
                    self.assertEqual(len(paths(tree, i)), 15)
            self.assertTrue(certificate(tree, scores.double().log_softmax(-1)).optimal().all())

    def test_batched_full_geometry_and_node_identity(self):
        torch.manual_seed(5)
        scores = 4*torch.randn(4, 15, 16, 16)
        scores[:, 2::3] = scores[:, 2::3, :1].clone()
        lp = scores.double().log_softmax(-1)
        tree = pack(scores)
        for _ in range(15):
            tree = refine(tree, scores)
        for i, table in enumerate(lp.tolist()):
            self.assertSetEqual(paths(tree, i), set(best_first(table, 15)))
        self.assertTrue(certificate(tree, lp).optimal().all())
        with self.assertRaises(ValueError):
            certificate(tree, scores.double())
        with self.assertRaises(ValueError):
            refine(tree, scores[:, :, :-1])
        with self.assertRaises(ValueError):
            certificate(tree, lp.float())
