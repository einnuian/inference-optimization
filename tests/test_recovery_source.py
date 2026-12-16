"""Check missed edges and predecessor provenance on causal single-prefix grids."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.committed_grid import table
from training.reuse.recovery_value import Event
from training.reuse.recovery_source import example, predecessor_counts


class TrainingSource(TestCase):
    def test_training_schedule(self):
        y = [8,6,4,23,5,21,1,15,28,9,2]
        data,checks = table(toy(),4,torch.randn(4,len(y)+3,16),y)
        bounds = dict(checks=checks["direct_calls"])
        row = dict(checks=checks,bounds=bounds)
        # This synthetic answer was sampled independently of the toy teacher.
        checks["teacher_single_changes"] = 1
        with self.assertRaises(ValueError):
            example(data,y,row)
        del checks["teacher_single_changes"]
        r = example(data,y,row)
        self.assertEqual(len(r["events"]),len(y)-1)
        self.assertEqual(r["calls"],bounds["checks"])
        self.assertEqual(r["stats"]["anchors"],len(y)-1)
        self.assertLessEqual(sum(r["predecessors"].values()),len(y)-2)
        for key in ("target","candidates","scores"):
            corrupt = deepcopy(data)
            if key=="target":
                corrupt[key][0,0] += 1
            elif key=="scores":
                corrupt[key][0,0,0,0] = float("nan")
            else:
                corrupt[key][0,0,1] = data[key][0,0,0]
            with self.assertRaises(ValueError):
                example(corrupt,y,row)
        bounds["checks"] += 1
        with self.assertRaises(ValueError):
            example(data,y,row)

    def test_provisional_predecessors(self):
        # The first transition follows a second-choice predecessor. The next
        # transition rejoins the greedy path. The last correction is terminal.
        scores = torch.zeros(7,7,16,16)
        scores[...,0] = 1.
        scores[0,0,:,4] = 5
        scores[0,1,4,2] = 5
        target = torch.zeros(7,7,dtype=torch.long)
        target[0,:3] = torch.tensor([5,2,-1])
        data = dict(scores=scores,target=target)
        events = [Event(3,"absent"),None,None,Event(2,"pruned"),None,
                  Event(2,"terminal"),None]
        route = [ev or Event(1,"pruned") for ev in events]
        self.assertEqual(predecessor_counts(data,route),{
            "1/anchor/accepted":3,"2/different/accepted":1,"3/same/absent":1,"2/same/pruned":1})
        target[0,0] = -1
        with self.assertRaises(ArithmeticError):
            predecessor_counts(data,route)
