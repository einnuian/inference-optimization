from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.decode import decode_head
from training.reuse.mtp_replay import aggregate, evaluate, ranking_summary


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

    def test_ranking_separates_width_and_score_scaling(self):
        torch.manual_seed(23)
        emb = nn.Embedding(32, 4)
        out = nn.Linear(4, 32, bias=False)
        head = NS(markov_head_type="vanilla", markov_w1=emb, markov_w2=out,
                  compute_step_bias=lambda ids, h: out(emb(ids)))
        base, x = torch.randn(1, 7, 32), torch.tensor([14])
        path = decode_head(NS(markov_head=head), base, x)[0].tolist()
        cases = []
        for i, truth in enumerate((path, path[:1], [35], path[:3]+[35], [4, 2, 12, 1])):
            old = evaluate(head, base, x, truth, path)
            new = evaluate(head, base, x, truth, path, ranking=True)
            self.assertEqual(old, {k: new[k] for k in old})
            for t in (1, 2):
                self.assertLessEqual(new[f"best-15-t{t}"], new[f"best-31-t{t}"])
                self.assertLessEqual(new[f"best-31-t{t}"], len(truth))
            if i == 2:
                self.assertEqual(set(new.values()), {0})
            cases.append(dict(group=i, length=len(truth), hits=new))
        table = ranking_summary(cases)
        self.assertEqual(len(table), 13)
        for row in table:
            a, b = row["method"], row["control"]
            expected = sum(x["hits"][a]-x["hits"][b] for x in cases)
            self.assertEqual(row["total"]-row["control_total"], expected)
            self.assertAlmostEqual(row["delta"], expected/len(cases))
        del cases[-1]["hits"]["best-31-t1"]
        with self.assertRaises(ValueError):
            ranking_summary(cases)
