"""Recompute parent bounds and keep the validation set outside the screen."""
from unittest import TestCase
from training.reuse.parent_report import check, bounds


class Outputs(TestCase):
    def test_signature_and_paths(self):
        ref = dict(i=13, length=11, sha="a", split="train")
        steps = list(range(8, 0, -1))+[2, 1]
        row = dict(prompt=13, model="a", length=11, source="a",
                   steps=dict(chain=steps, **{"global": steps}),
                   checks=dict(single_probes=10, anchors=10, direct_calls=2, batch_calls=2))
        row["bounds"] = bounds(row)
        self.assertEqual([v["ideal"] for v in check(row, 5, ref, "a")], [1, 1])
        for bad in (dict(ref, i=12), dict(ref, split="validation"), dict(ref, sha="b")):
            with self.assertRaises(ValueError):
                check(row, 5, bad, "a")
        for bad in (dict(row, bounds={}), dict(row, model="b"),
                    dict(row, checks=dict(row["checks"], teacher_single_changes=1))):
            with self.assertRaises(ValueError):
                check(bad, 5, ref, "a")
