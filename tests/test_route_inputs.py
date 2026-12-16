"""Challenge incomplete and inconsistent replay receipts."""
from pathlib import Path
import json
import tempfile
import unittest

import torch

from test_route_study import specimen
from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import digest
from training.reuse.leaf_value import measure, table_moves
from training.reuse.route_inputs import (BATCH, FIXED, GRID, KEY, RULE, RULES, load_payload,
                                         math_audit, single_part, verified_part, verify_compact)


class Inputs(unittest.TestCase):
    def test_fixed_measurement_and_zero_answers(self):
        data = specimen(2)
        bounds = measure(table_moves(data.table, (8,))[8])
        row = dict(bounds=bounds, checks=dict(anchors=16, single_probes=16, direct_calls=bounds["checks"]))
        self.assertEqual(verify_compact(row, data.table), data.limits)
        row["checks"]["teacher_single_changes"] = 1
        with self.assertRaises(ValueError):
            verify_compact(row, data.table)
        zero = dict(bounds=dict(measure([])), checks={})
        self.assertEqual(verify_compact(zero, {})["starts"], 0)

    def test_mismatched_cache_routes_are_reported(self):
        d = dict(scores=2, candidates=1, trees=1, advances=1)
        r = dict(calls=6, table_calls=5, same_route=False, differences=d)
        row = dict(audit=dict(departures=[2, 4], routes=dict.fromkeys(RULES, r)))
        bound = dict.fromkeys(RULES, 5)
        self.assertEqual(math_audit(row, bound, 30)["teacher_changes"], 2)
        with self.assertRaises(ValueError):
            math_audit(row, bound, 4)
        r["same_route"] = True
        with self.assertRaises(ValueError):
            math_audit(row, bound, 30)

    def test_hashed_labels_and_log(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            data = p/"1.pt"
            torch.save(dict(prompt="p", answer="a", tensor=torch.zeros(2)), data)
            self.assertEqual(set(load_payload(data, sha_file(data), "p", "a")), {"tensor"})
            with self.assertRaises(ValueError):
                load_payload(data, sha_file(data), "p", "b")
            with self.assertRaises(ValueError):
                load_payload(data, "wrong", "p", "a")
            manifest = {"index": 1}
            sig = dict(rule=RULE, batch=BATCH, capture=digest(manifest), split="s",
                       checkpoint=FIXED[4608], key=KEY, release=GRID, threads=16)
            log = p/"grids.jsonl"
            log.write_text(json.dumps(dict(i=0, split="train", source="q", signature=sig))+"\n")
            rec = dict(sha256=sha_file(log), count=1, signature=sig)
            source = [dict(i=0, sha="q", split="train")]
            write_json(p/"complete.json", rec)
            checked, rows = single_part(p, dict(identity="s"), manifest, source)
            self.assertEqual(checked, rec)
            with self.assertRaises(ValueError):
                single_part(p, dict(identity="s"), {}, source)
            with self.assertRaises(ValueError):
                verified_part(p, log.name, 2)
            log.write_text("bad")
            with self.assertRaises(ValueError):
                verified_part(p, log.name, 1)
