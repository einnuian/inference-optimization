"""Check capacity, prompt precedence, tie handling and causal inputs."""
import unittest
import torch

from training.reuse.forecast_vocab import RULES, choose, ranking


class VocabularyTests(unittest.TestCase):
    @staticmethod
    def select(scores, ids=(12, 11, 2, 1), **options):
        freq = torch.arange(39, 9, -1)
        kwargs = dict(sizes=(16, 20), reserve=4, context=2)
        return choose(freq, torch.tensor(ids), scores, **{**kwargs, **options})

    def test_probability_across_positions_and_capacity(self):
        logits = torch.zeros(3, 40)
        logits[0, 6] = 6
        logits[1] += 100
        logits[1, 7:10] += 5
        logits[2, 4] = 10
        self.assertEqual(int(ranking(logits).argmax()), 4)
        rows = self.select(logits)
        self.assertEqual(len(rows), len(RULES)*2)
        for k in (16, 20):
            core = set(range(40-k+4, 40))
            for name, extra in [("fixed", set(range(40-k, 44-k))),
                                ("first", set(range(40-k, 44-k))),
                                ("forecast", {4, 6, 7, 8}),
                                ("prompt", {1, 2, 43-k, 42-k}),
                                ("combined", {1, 2, 4, 6})]:
                self.assertEqual(rows[name, k].tolist(), sorted(core | extra))

    def test_prompt_repeats_and_global_id_ties(self):
        a = torch.zeros(3, 40)
        a[:, 39] = 10
        for ids, extra in [([9, 9], [0, 1, 2, 9]), ([38, 39], [0, 1, 2, 3])]:
            out = self.select(a, ids)
            self.assertEqual(out["combined", 16][:4].tolist(), extra)
        first = self.select(a, [14, 10, 2, 1])
        later = self.select(a, [3, 5, 2, 1])
        for key in first:
            self.assertTrue(torch.equal(first[key], later[key]))

    def test_reject_invalid_inputs(self):
        scores = torch.zeros(3, 40)
        for changes in (dict(reserve=1), dict(sizes=(16, 16)), dict(sizes=(15,)),
                        dict(ids=[1]), dict(ids=[3, 40]), dict(ids=[3, -1])):
            with self.assertRaises(ValueError):
                self.select(scores, **changes)
        for bad in (scores[0], scores.fill_(float("nan")), torch.ones(2, 40, dtype=torch.long)):
            with self.assertRaises(ValueError):
                self.select(bad)
        with self.assertRaises(ValueError):
            choose(torch.tensor([0, 1]*12), torch.tensor([1, 2]), torch.zeros(2, 40),
                   sizes=(16,), reserve=4, context=2)
