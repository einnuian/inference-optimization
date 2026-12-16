"""Exercise the six-way audit with complete and deliberately damaged traces."""
from copy import deepcopy
import csv
import io
import unittest

from training.reuse.artifacts import digest
from training.reuse.matched_calls import STEP, audit
from training.reuse.matched_pairs import ORDER, inspect, reports
from training.reuse.paired import export


def sample(i):
    x, y = [9], list(range(i+9))
    details, totals = {}, {}
    for j, name in enumerate(ORDER):
        details[name], totals[name] = {}, {}
        for k in ("route", "common"):
            path = []
            for start in range(0, len(y)-1, STEP if k == "common" else j+1):
                n = min(len(y)-start-1, 7)
                guesses = list(range(start+1, start+1+j))+[100]*(7-j)
                path.append(dict(start=start, guesses=guesses, hits=min(n, j), available=n,
                                 advance=min(j+1, len(y)-1-start)))
            details[name][k] = path
            totals[name][k] = audit(path, y, fixed=k == "common")
    row = dict(teacher=dict(departures=[], choices=digest(y)), prompt=digest(x), answer=digest(y),
               length=len(y), index=i, totals=totals)
    return i, x, y, row, details


class MatchedPairs(unittest.TestCase):
    def setUp(self):
        self.rows = [r for i in range(24) for r in inspect(*sample(i))]

    def test_full_report_and_csv(self):
        a, b = reports(self.rows)
        self.assertEqual((len(a), len(b)), (12, 15))
        self.assertEqual(a[0]["rounds"], sum(range(8, 32)))
        self.assertEqual(a[1]["matched1"], 0)
        self.assertEqual(a[-1]["matched5"], a[-1]["eligible5"])
        self.assertEqual(b[0]["wins"], 24)
        self.assertAlmostEqual(b[0]["break_even_ratio"], a[0]["rounds"]/a[2]["rounds"])
        rows = list(csv.DictReader(io.StringIO(export(self.rows))))
        self.assertEqual(reports(rows[::-1]), (a, b))

    def test_deliberate_damage_to_record(self):
        for key in ("teacher", "total", "token", "answer", "model", "prefix"):
            i, x, y, r, v = sample(15)
            if key == "teacher":
                r["teacher"]["departures"] = [4]
            elif key == "total":
                r["totals"][ORDER[0]]["route"]["hits"] += 1
            elif key == "token":
                v[ORDER[0]]["route"][0]["guesses"][-1] = -1
            elif key == "answer":
                y[1] += 1
            elif key == "model":
                v.pop(ORDER[2])
            else:
                v[ORDER[0]]["common"][0]["guesses"][-1] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                inspect(i, x, y, r, v)

    def test_require_same_questions_and_lengths(self):
        for field in ("length", "stratum", "eligible7", "teacher_changes", "matched1", "advance"):
            rows = deepcopy(self.rows)
            rows[1 if field == "eligible7" else 0][field] += 10
            with self.subTest(field=field), self.assertRaises(ValueError):
                reports(rows)
        with self.assertRaises(ValueError):
            reports(self.rows[:-1]+self.rows[:1])
