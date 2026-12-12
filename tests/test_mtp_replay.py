from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.decode import decode_head
from training.reuse.mtp_replay import aggregate, evaluate


class TestReplay(unittest.TestCase):
    def test_recursive_coverage_and_missing_tokens(self):
        torch.manual_seed(3)
        e = nn.Embedding(32, 4)
        o = nn.Linear(4, 32, bias=False)
        head = NS(markov_head_type="vanilla", markov_w1=e, markov_w2=o,
                  compute_step_bias=lambda ids, h: o(e(ids)))
        b, a = torch.randn(1, 7, 32), torch.tensor([8])
        full = decode_head(NS(markov_head=head), b, a)[0].tolist()
        for n in (1, 2, 5, 7):
            row = evaluate(head, b, a, full[:n], full)
            self.assertEqual(row["recursive-15-protected"], n)
            self.assertEqual(row["full"], n)
        self.assertEqual(set(evaluate(head, b, a, [32], full).values()), {0})
        with self.assertRaises(ValueError):
            evaluate(head, b, a, full, [-1]*7)

    def test_groups_censoring_and_intervals(self):
        data = [dict(group=i, length=i+1, hits={"full": i, "tree": i+1}) for i in range(7)]
        s = aggregate(data)[1]
        self.assertEqual((s["delta"], s["low"], s["high"]), (1., 1., 1.))
        self.assertEqual(s["hits_2"], s["eligible_2"])
        self.assertEqual(s["eligible_7"], 1)
        with self.assertRaises(ValueError):
            aggregate(data*2)
        data[-1]["hits"]["tree"] = 8
        with self.assertRaises(ValueError):
            aggregate(data)
