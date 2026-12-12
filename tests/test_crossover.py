import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.reuse import crossover as c


class TestCrossover(unittest.TestCase):
    def test_windows_share_neither_an_anchor_nor_labels(self):
        self.assertIsNone(c.offsets(64, 0))
        for cursor in range(10):
            a, b = c.offsets(930, cursor)
            cuts = c.sample_cuts(930, 64, 42, cursor)
            self.assertIn(a, cuts)
            self.assertNotIn(b, cuts)
            self.assertGreaterEqual(min(abs(b-i) for i in cuts), 7)
            self.assertGreaterEqual(min(abs(a-i) for i in cuts if i != a), 7)
            self.assertLessEqual(max(a, b)+7, 930)

    def test_unique_exposure(self):
        train = [dict(group_id=i, completion_ids=[1]*896) for i in [8, 9, 8, 7]]
        order = [0, 2, 1, 3]
        tasks, n = c.choose(train, order, {0: 3, 2: 4, 1: 1, 3: 7})
        self.assertEqual(n, 2)
        self.assertEqual({(r[0], r[1], r[2]) for r in tasks}, {(2, 1, 1), (3, 3, 7)})
        for swap in ({0: 4, 3: 4}, {5: 2}):
            with self.assertRaises(ValueError):
                c.choose(train, order, swap)
        with self.assertRaises(ValueError):
            c.choose(train, [0, 1, 0], {1: 3})

    def test_direction_and_pair_bootstrap(self):
        def score(h):
            return dict(first=int(h>0), both=int(h>=2), consecutive=h, kl=4.-h)
        def cell(p, q, n=7):
            return {"n": n, c.PRIMARY: score(p), c.REPLACED: score(q)}
        records = [dict(pair=i, original=dict(direct=cell(3, 1), other=cell(2, 2)),
                        public=dict(direct=cell(0, 2), other=cell(2, 2))) for i in range(8)]
        records[1]["original"]["other"]["n"] = 1
        result = {(r["metric"], r["position"]): r for r in c.summarize(records, 500)}
        a = result["consecutive", "interaction"]
        self.assertEqual((a["low"], a["change"], a["high"]), (2., 2., 2.))
        self.assertEqual(result["first", "direct"]["change"], .5)
        self.assertEqual(result["kl", "interaction"]["high"], -2.)
        self.assertEqual(result["both", "other"]["pairs"], 7)
        self.assertEqual(result["first", "other"]["pairs"], 8)
        with self.assertRaises(ValueError):
            c.summarize([records[0]]*2)
        records[0]["public"]["other"][c.PRIMARY]["kl"] = float("nan")
        with self.assertRaises(ValueError):
            c.summarize(records, 100)

    def test_causal_offsets_and_reverse_cache_order(self):
        class Teacher:
            def model(self, input_ids, **kwargs):
                features = input_ids[:, :, None].float()
                return SimpleNamespace(last_hidden_state=features, hidden_states=(None, features))
            def get_output_embeddings(self):
                return lambda y: y
        config = SimpleNamespace(window=3, taps=[0])
        models = {k: SimpleNamespace(c=config) for k in (c.PRIMARY, c.REPLACED)}
        row = dict(prompt_ids=[0, 1, 2], completion_ids=list(range(3, 30)))
        positions, memory = [], []
        def repair(tgt, y, start, recorded, gold, eos):
            positions.append(start)
            self.assertEqual(recorded[0], start+1)
            return gold
        def score(m, t, frame, teacher):
            memory.append((int(frame["memory"][0][-1]), int(frame["previous"][0])))
            self.assertTrue(torch.equal(frame["previous"], teacher[:, 0]))
            return dict(hits=2, kl=[.15])
        with patch.object(c, "repair_teacher", repair), patch.object(c, "compact_score", score):
            result = c.scores_at(Teacher(), models, row, 3, 13, {80})
        self.assertEqual(positions, [15, 5])
        self.assertEqual(memory, [(14, 15)]*2 + [(4, 5)]*2)
        self.assertEqual(result["direct"][c.PRIMARY]["both"], 1)
        with self.assertRaises(ValueError):
            c.scores_at(Teacher(), models, row, 3, 7, {80})


if __name__ == "__main__":
    unittest.main()
