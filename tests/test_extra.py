import unittest

from training.reuse.extra import START, Substitution, convert
from training.refresh_warmup import sample_cuts


class ExtraTest(unittest.TestCase):
    def test_matching_protects_order_cuts_and_later_turns(self):
        def row(i, n, tag, turn=1):
            return dict(group_id=i, completion_ids=list(range(n)), source=tag, turn_index=turn)
        local = [row(0, 5, "math"), row(1, 5, "math"), row(2, 5, "math"),
                 row(3, 5, "code", 3), row(4, 10, "code", 2), row(5, 4, "math")]
        class Pool(list):
            @property
            def lengths(self):
                return [len(r["completion_ids"]) for r in self]

            @property
            def sources(self):
                return [r["source"] for r in self]

        other = Pool([row(11, 5, "math"), row(12, 5, "code"), row(13, 10, "code")])
        order = [2, 1, 0, 3, 4, 5]
        view = Substitution(local, other, order, start=1)
        self.assertEqual(view.swap, {1: 0, 4: 2})
        self.assertEqual(view.provenance["replaced_tokens"], 15)
        self.assertEqual([view[i]["group_id"] for i in order], [2, 11, 0, 3, 13, 5])
        for cue, i in enumerate(order):
            def cuts(r):
                return sample_cuts(len(r["completion_ids"]), 64, 42, cue)
            self.assertEqual(cuts(view[i]), cuts(local[i]))
        with self.assertRaises(ValueError):
            Substitution(local, other, order+[2], 1)
        with self.assertRaises(ValueError):
            Substitution(local, other, order, len(order)-1)

    def test_restore_exact_optimizer_and_rng(self):
        ck = dict(signature=1, progress=dict(step=START, best=2), rng=3, cuda_rng=4,
                  optimizer=dict(state={1: 7}))
        best = dict(signature=1, best=2)
        a, b = convert(ck, best, 1, 8)
        self.assertIs(a["optimizer"], ck["optimizer"])
        self.assertEqual((a["rng"], a["cuda_rng"], a["signature"], b["signature"]), (3, 4, 8, 8))
        self.assertEqual((ck["signature"], best["signature"]), (1, 1))
        with self.assertRaises(ValueError):
            convert(ck, best, 2, 8)
