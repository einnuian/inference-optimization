"""Keep the same draft for both independent labels and verify their binding to each case."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from training.candidate_retention import sha_file, write_json
from training.reuse import dual_reference as dual
from training.reuse.fresh_reference import assess
from training.reuse.pilot import append


class DualReferenceTests(TestCase):
    def setUp(self):
        self.prefix = torch.tensor([7, 8])
        old, new = [1, 2, 3], [1, 5]
        scores = [torch.eye(8)[v] for v in new]
        self.stats = assess(old, new, scores, 3, [5])
        self.row = dict(panel="selection", case=1, horizon=3, id="a",
                        prefix=dual.digest(self.prefix.tolist()), saved=old, fresh=new, stats=self.stats)
        self.args = ("selection", 1, self.prefix, dict(greedy=old), dict(id="a", panel="selection", recorded=3))

    def test_preserve_different_horizons(self):
        old, new = dual.aligned(self.row, *self.args, eos=[5], vocab=8)
        drafts = {k: ([1, 2, 3, 2, 3, 2, 3], [(1,), (1, 2)], [(1,), (1, 2), (1, 5)])
                  for k in dual.METHODS}
        evidence = dual.grading(drafts, old, new)
        self.assertEqual(evidence["saved_eligible"], 3)
        self.assertEqual(evidence["fresh_eligible"], 2)
        for key in dual.METHODS:
            self.assertEqual(evidence["saved_"+key+"_chain"], 3)
            self.assertEqual(evidence["fresh_"+key+"_chain"], 1)
            self.assertEqual(evidence["fresh_"+key+"_tree15"], 1)
            self.assertEqual(evidence["fresh_"+key+"_tree31"], 2)
        same = dict(self.row, fresh=old, stats=assess(old, old, [torch.eye(8)[v] for v in old], 3, [5]))
        self.assertEqual(dual.aligned(same, *self.args, eos=[5], vocab=8), (old, old))

    def test_invalid_order_stop_and_corrupt_flags(self):
        for changes in (dict(case=2), dict(panel="additional"), dict(prefix="other"), dict(id="b"),
                        dict(horizon=2), dict(fresh=[5, 1]), dict(saved=[2, 1, 4]), dict(fresh=[1]),
                        dict(fresh=[1, 9, 2]), dict(stats=dict(self.stats, score_margin=-1)),
                        dict(stats=dict(self.stats, all_same=1)), dict(stats=dict(self.stats, matching=2))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dual.aligned(dict(self.row, **changes), *self.args, eos=[5], vocab=8)

    def test_accept_the_producer_format_and_check_both_hashes(self):
        with TemporaryDirectory() as d, mock.patch.object(dual, "COUNTS", {"selection": 1}):
            folder = Path(d)
            raw, report = folder/"references.jsonl", folder/"agreement.csv"
            with raw.open("x") as f:
                append(f, self.row)
            report.write_text(dual.export([dict(panel="selection", case=1, horizon=3, **self.stats)]))
            receipt = dict(release=dual.REFERENCE_RELEASE, teacher=dual.TARGET, eos=dual.EOS,
                           original=dual.FEATURES, platform=dict(threads=16), counts=dual.COUNTS,
                           references=sha_file(raw), agreement=sha_file(report))
            write_json(folder/"study.json", receipt)
            self.assertEqual(dual.references(folder), [self.row])
            report.write_text(report.read_text()+"\n")
            with self.assertRaises(ValueError):
                dual.references(folder)
            write_json(folder/"study.json", dict(receipt, agreement=sha_file(report)))
            with self.assertRaises(ValueError):
                dual.references(folder)
            raw.write_text(raw.read_text()+"\n")
            with self.assertRaises(ValueError):
                dual.references(folder)
