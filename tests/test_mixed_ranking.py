"""A discrepant DSpark path stays visible in both the raw and paired analyses."""
import csv
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from training.reuse import mixed_ranking as mr
from training.reuse.artifacts import digest
from training.reuse.paired import export

DIR = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
STEM = "mixed-ranking-14393324-14393325"


def panel():
    # Same offset, total and number of calls as the measured discrepancy.
    a = [4]*17+[3]*7+[4]+[4]*7+[3]*2
    b = a[:24]+[3, 1]+a[25:]
    old, new = [], []
    for i in range(64):
        row = dict(index=i, prompt=str(i), answer=str(i), length=128, stopped=False)
        x, y = {}, {}
        for m, p, q in mr.SHARED:
            x.setdefault(m, {})[p] = list(a)
            y.setdefault(m, {})[q] = list(b if i == 20 and m == "dspark" else a)
        old.append(dict(**row, paths=x))
        new.append(dict(**row, paths=y))
    return old, new


class MixedStudyTest(TestCase):
    def test_difference_is_pinned_to_the_first_call_and_remaining_path(self):
        old, new = panel()
        d, = mr.deviations(old, new)
        self.assertEqual((d["case"], d["first_call"], d["offset"], d["earlier"], d["later"]),
                         (21, 25, 89, 4, 3))
        h = digest([[r["paths"][m][k] for r in old] for m, k, _ in mr.SHARED])
        with patch.dict(mr.REPLAY, {64: h}), patch.object(mr, "pair"), \
                patch.object(mr, "count_ranking", return_value="observed"):
            self.assertEqual(mr.verify(old, new), "observed")
            p = new[20]["paths"]["dspark"]["original"]
            p[-1] += 1
            p[-2] -= 1
            with self.assertRaisesRegex(ValueError, "additional advance"):
                mr.verify(old, new)
            new[4]["paths"]["dspine-long"]["half"].reverse()
            with self.assertRaisesRegex(ValueError, "differences changed"):
                mr.verify(old, new)

    def test_reject_changed_inputs(self):
        a, b = panel()
        for k in mr.IDENTITY_FIELDS:
            with self.subTest(k=k), self.assertRaises(ValueError):
                mr.deviations(a, [dict(b[0], **{k: None}), *b[1:]])
        with self.assertRaises(ValueError):
            mr.load([])

    def test_public_records_and_paired_deletion(self):
        with (DIR/(STEM+".csv")).open() as file:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(file)]
        result = mr.sensitivity(rows)
        self.assertEqual(export(result), (DIR/(STEM+"-changes.csv")).read_text())
        subset = [(r["cases"], r["checks"], r["new_checks"]) for r in result
                  if r["reference"] == "dspark-original" and r["method"] == "dspark-confidence"]
        self.assertEqual(subset, [(64, 1201, 1182), (63, 1166, 1149)])
        with self.assertRaises(ValueError):
            mr.sensitivity(rows[::-1])
