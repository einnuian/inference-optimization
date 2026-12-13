"""Check the one-factor interventions and reconstruction of all four scores."""
from unittest import TestCase

import torch

from test_branch_summary import sample
from test_compact import Frozen, TOY
from training.reuse.branch_confirm import MODELS, per_case
from training.reuse.compact import Compact, CompactDraft
from training.reuse.cross_references import changed, combine


class TestCross(TestCase):
    @staticmethod
    def inputs():
        data = sample()
        off = [dict(x, length=7 if x["length"] == 6 else 6) for x in data if not x["same_reference"]]
        return data, off

    def test_agreement_implies_repeated_score_and_different_header(self):
        rows, off = self.inputs()
        output = combine(rows, off, 4)
        self.assertEqual(len(output), 192)
        for a, b in zip(output[::2], output[1::2], strict=True):
            self.assertEqual(a["protocol"], a["reference"])
            self.assertNotEqual(b["protocol"], b["reference"])
            self.assertEqual(a["protocol"], b["protocol"])
            if a["window"] == 3:
                self.assertEqual(a["length"]+b["length"], 13)
            else:
                self.assertEqual(dict(a, reference=b["reference"]), b)

    def test_fail_closed(self):
        rows, off = self.inputs()
        for bad in (off[:-1], off+off, off[::-1]):
            with self.assertRaises(ValueError):
                combine(rows, bad, 4)
        for key in ("length", "first_rank", "tree31", "roots15", "common", "base"):
            altered = [r.copy() for r in off]
            altered[0][key] += 1
            with self.assertRaises(ValueError, msg=key):
                combine(rows, altered, 4)

    @torch.inference_mode()
    def test_equal_states_leave_only_the_reference_effect(self):
        torch.manual_seed(83)
        net = Frozen()
        models = {k: Compact(TOY).eval() for k in MODELS}
        drafts = {k: CompactDraft(m, net, "fresh") for k, m in models.items()}
        frame = dict(previous=torch.tensor([2]), memory=[torch.randn(6, TOY.target) for _ in TOY.taps],
                     greedy=[5, 2, 1])
        pair = frame, dict(frame, greedy=[6, 4])
        orig = per_case(1, pair, models, drafts)
        off = changed(1, pair, models, drafts, orig)
        out = combine(orig, off, 1)
        for row in out:
            baseline = next(x for x in orig if x["protocol"] == row["reference"]
                            and x["seed"] == row["seed"] and x["model"] == row["model"])
            self.assertEqual(row, dict(baseline, reference=row["reference"], protocol=row["protocol"]))
        with self.assertRaises(ValueError):
            changed(1, pair, models, drafts, orig[:-1])
        with self.assertRaises(ValueError):
            changed(1, (frame, frame), models, drafts, orig)
        with self.assertRaises(ValueError):
            changed(1, (frame, dict(pair[1], previous=torch.tensor([1]))), models, drafts, orig)
