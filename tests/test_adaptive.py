import itertools
import unittest

import torch

from training.reuse.adaptive import carry, evaluate, expected_gain, hindsight, route
from training.reuse.fork import pack


class TestWidth(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(27)
        self.z = torch.randn(12, 11, 4, 4)

    def test_mass_matches_packed_prefix_probabilities(self):
        for scores in (self.z, self.z.round(), self.z*0):
            mean = []
            prob = scores.softmax(-1)
            for k in (15, 31):
                tree = pack(scores, k, alternatives=2, path_order=True)
                expected = []
                for i in range(len(scores)):
                    weights = [1.]
                    for j in range(k):
                        parent = tree.parent[i,j].item()
                        lane = int(tree.lane[i,parent-1]) if parent else 0
                        depth, token = int(tree.depth[i,j])-1, int(tree.lane[i,j])
                        weights.append(weights[parent]*float(prob[i,depth,lane,token]))
                    expected.append(sum(weights))
                mean.append(torch.tensor(expected))
            torch.testing.assert_close(expected_gain(scores), mean[1]/mean[0]-1)

    def test_reroot_sees_only_old_grid_and_committed_lane(self):
        step = torch.arange(12) % 5 + 1
        ids = torch.arange(12) % 4
        result = carry(self.z, step, ids)
        for i, s in enumerate(step):
            base = self.z[i:i+1, s:].clone()
            base[:, 0, 0] = self.z[i, s, ids[i]]
            torch.testing.assert_close(result[i], expected_gain(base)[0])
        self.assertTrue((carry(self.z, step+6, ids) == -1).all())
        self.assertTrue((carry(self.z, step, ids-4) == -1).all())

    def test_hindsight_matches_exhaustive_search(self):
        step = [[2, 1, 2, 1, 1], [3, 3, 3, 2, 1]]
        for penalty in (0, 10, 80, 125):
            costs = []
            for actions in itertools.product((0,1), repeat=5):
                at = cost = 0
                while at < 5:
                    a = actions[at]
                    cost += 100+a*penalty
                    at += step[a][at]
                costs.append(cost)
            self.assertEqual(hindsight(step, penalty)["cost100"], min(costs))

    def test_decision_precedes_reward(self):
        fixed = [[1]*4, [1]*4]
        save = [[-1.]*4]*2
        for rule in ("lag", "reroot"):
            row = route(fixed, [0.,0.,0.,1.], save, rule, 10)
            self.assertEqual(row["wide"], 0)
        self.assertEqual(route(fixed, [0.,0.,0.,1.], save, "current", 10)["wide"], 1)
        for label in (torch.randint(-1, 4, (12,11)), torch.full((12,11), -1)):
            rows = list(evaluate(dict(scores=self.z, target=label)))
            self.assertEqual({r["method"] for r in rows},
                             {"hindsight","fixed15","fixed31","current","lag","reroot"})
            for r in rows:
                self.assertLessEqual(r["wide"], r["rounds"])
                self.assertEqual(r["cost100"], 100*r["rounds"]+r["overhead"]*r["wide"])
