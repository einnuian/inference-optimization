from copy import deepcopy
import unittest

from training.reuse.artifacts import digest
from training.reuse.exposure import BEFORE, NAMES
from training.reuse.exposure_summary import summarize, verify_pairs
from training.reuse.train import BATCH


def case(j, hits):
    def score(n):
        return dict(hits=n, base_hits=n, forced=[1]*n+[0]*(7-n), first_rank=1,
                    same_first=1, kl=[1/(1+n)]*7)
    def arm(i, cut):
        return dict(cut=cut, confidence=.8, agreement=7, length=7,
                    models=dict(zip(NAMES, [score(k) for k in hits[i:i+2]])))
    return dict(pair=j+1, group=digest(j), tokens=110, update=BEFORE+1,
                trained=arm(0, 6), other=arm(2, 95))


class TestExposureSummary(unittest.TestCase):
    def test_pairing_cancels_shared_variation(self):
        data = [case(i, (1, 2+i, 0, i)) for i in range(4)]
        rows = {x["metric"]: x for x in summarize(data, trials=150)}
        s = rows["matched_prefix"]
        self.assertEqual((s["interaction"], s["low"], s["high"]), (1., 1., 1.))
        self.assertEqual(s["other_change"], 1.5)
        data[1]["other"]["length"] = 1
        rows = {x["metric"]: x for x in summarize(data)}
        self.assertEqual(rows["prefix_2"]["pairs"], 3)
        self.assertEqual(rows["first"]["pairs"], 4)
        with self.assertRaises(ValueError):
            summarize(data, trials=3)

    def test_checks_group_cuts_and_scores(self):
        data = [case(i, (1, 2+i, 0, i)) for i in range(4)]
        rows = [dict(group_id=i, completion_ids=range(110)) for i in range(4)]
        plan = [(BEFORE*BATCH+j, j, 6, 95) for j in range(4)]
        verify_pairs(data, rows, plan)
        for field, value in (("group", digest(2)), ("tokens", 100), ("pair", 4), ("update", BEFORE)):
            altered = deepcopy(data)
            altered[0][field] = value
            with self.assertRaises(ValueError):
                verify_pairs(altered, rows, plan)
        for field, value in (("cut", 5), ("confidence", 2), ("length", 0)):
            altered = deepcopy(data)
            altered[0]["trained"][field] = value
            with self.assertRaises(ValueError):
                verify_pairs(altered, rows, plan)
        with self.assertRaises(ValueError):
            verify_pairs(data[:-1], rows, plan)
