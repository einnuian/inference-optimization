"""Check both transfer contrasts and detect drift in shared trajectories."""
from copy import deepcopy
from unittest import TestCase

from training.reuse.pool_math_effects import (DEPTHS, RULES, TARGET, analyze, check_path, validate)


def trial(i):
    audit = dict(choices="fixture", departures=[])
    data = dict(index=i, length=5, original=str(i), teacher=audit)
    base = dict(index=i, length=5, sha256=str(i), audit={**audit, "routes":{}})
    original = {}
    for model,rules in RULES.items():
        first = [[0,1,"absent"],[1,2,"pruned"],[3,1,"end"]]
        alt = [[0,2,"pruned"],[2,2,"end"]]
        paths = {k:deepcopy(alt if k==TARGET else first) for k in rules}
        checks = dict(starts=4)
        if model=="spine":
            checks["widened_rounding"] = 2
        data[model] = dict(paths=paths,checks=checks)
        original[model,i] = deepcopy(first)
    return data,base,original


class TestTransferEffects(TestCase):
    def test_validation(self):
        row,baseline,original = trial(2)
        validate(row,baseline,original)
        for key,rules in RULES.items():
            for field,value in (("paths",{}), ("checks",dict(starts=2,widened_rounding=0))):
                changed = deepcopy(row)
                changed[key][field] = value
                with self.assertRaises(ValueError):
                    validate(changed,baseline,original)
            changed = deepcopy(row)
            changed[key]["paths"][rules[0]][0][2] = "pruned"
            with self.assertRaises(ValueError):
                validate(changed,baseline,original)
        for field,v in (("index",0),("length",3),("original","changed"),("teacher",{})):
            with self.assertRaises(ValueError):
                validate(dict(row,**{field:v}),baseline,original)

    def test_steps(self):
        for d in DEPTHS.values():
            path = [[0,d+1,"depth"], [d+1,2,"end"]]
            self.assertEqual(check_path(path,d+4,d),dict(depth=1,end=1))
            for bad in (path[:1], path[1:], [[0,d+2,"depth"]], [[0,d+1,"absent"]], [[0,d,"end"]],
                        [[1,2,"absent"]],[[0,0,"end"]],[[0,2,"bad"]]):
                with self.assertRaises(ValueError):
                    check_path(bad,d+4,d)

    def test_equal_question_weight_and_break_even(self):
        rows = [trial(i)[0] for i in range(24)]
        table = analyze(rows)
        targets = [r for r in table["comparisons"] if r["primary"]]
        self.assertEqual(len(targets),2)
        self.assertEqual(len(table["totals"]),sum(map(len,RULES.values())))
        for r in targets:
            self.assertEqual(r["candidate"],TARGET)
            self.assertEqual(r["control"],RULES[r["model"]][0])
            self.assertEqual((r["saved"],r["baseline"],r["calls"]),(24,72,48))
            self.assertAlmostEqual(r["break_even_ratio"],1.5)
            for k in ("saved_pct","low","high","omit_low","omit_high"):
                self.assertAlmostEqual(r[k],100/3)
        with self.assertRaises(ValueError):
            analyze(rows[::-1])
