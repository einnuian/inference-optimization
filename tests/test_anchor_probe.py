"""Check latest-token controls, exclusion rules and donor weighting."""
from dataclasses import replace
import unittest

from training.reuse.anchor_probe import Probe, compare, distribution, extract, lengths, means, switches


def one(q, token, draft, start=0, anchor=5):
    return Probe(q, start, anchor, (token,)*7, (draft,)*7)


class Anchors(unittest.TestCase):
    def test_constant_output_control(self):
        points = [one(0, 1, 1), one(1, 2, 1), one(2, 3, 1)]
        perfect = [replace(r, draft=r.truth) for r in points]
        (a, b), rows = compare(dict(flat=points, conditioned=perfect))
        self.assertEqual(a["distinct_blocks"], 1)
        self.assertEqual(a["same_block"], 1)
        self.assertEqual((a["gain_first"], a["gain_length"]), (0., 0.))
        self.assertEqual((b["gain_first"], b["gain_length"]), (1., 7.))
        self.assertEqual(len(rows), 6)
        self.assertEqual(lengths([1, 2, 1], [1, 1, 1]), 1)

    def test_equal_weight_per_donor_question(self):
        points = [one(0, 1, 1), one(0, 1, 1, 16), one(1, 1, 1), one(2, 3, 2), one(2, 3, 2, 16)]
        points.extend([one(3, 1, 1, anchor=6), replace(one(4, 1, 1), truth=(1, 1))])
        rows = switches(points)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["donors"], 2)
        self.assertEqual(rows[0]["samples"], 3)
        self.assertEqual(rows[0]["same_first"], .5)
        self.assertEqual(rows[0]["other_length"], 3.5)
        self.assertEqual(means(rows)["covered_questions"], 3)
        self.assertEqual(means(switches(points[:2])), dict(eligible=0, covered_questions=0))

    def test_reject_misaligned_comparisons(self):
        p = one(0, 1, 1)
        with self.assertRaises(ValueError):
            compare({"x": [p], "y": [replace(p, anchor=2)]})
        with self.assertRaises(ValueError):
            distribution([p, p])
        with self.assertRaises(ValueError):
            distribution([replace(p, draft=(1, 1))])
        events = [dict(start=0, guesses=[1]*7, hits=1, advance=1, available=1)]
        self.assertEqual(extract(0, [5, 1], events), [replace(p, truth=(1,))])
        events[0]["guesses"][-1] = 999999
        with self.assertRaises(ValueError):
            extract(0, [5, 1], events)
