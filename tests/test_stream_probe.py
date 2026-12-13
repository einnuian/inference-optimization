"""Reconstruct all widths and ownership transitions from the saved run."""
from copy import deepcopy
import json
from unittest import TestCase

from test_stream_decode import run
from training.reuse.paired_decode import POLICIES
from training.reuse.stream_probe import evidence, verify


class ProbeTests(TestCase):
    def test_saved_decisions_match_calls(self):
        for policy in POLICIES:
            for refill in (False, True):
                rows, starts, report, _ = run(policy, [31, 9, 25, 11, 5, 31], refill)
                details = evidence(rows, starts, report["calls"], 35, {32}, policy, refill)
                record = json.loads(json.dumps(details))
                ids = [r[0] for r in rows]
                self.assertEqual(verify(ids, record, 35, {32}, policy, refill), report)
                for k in ("checks", "calls", "shared", "solo"):
                    invalid = deepcopy(record)
                    invalid["summary"][k] += 1
                    with self.assertRaises(ValueError):
                        verify(ids, invalid, 35, {32}, policy, refill)

    def test_reject_corrupted_records(self):
        rows, starts, report, _ = run("depth31", [12, 3, 25], True)
        details = evidence(rows, starts, report["calls"], 35, {32}, "depth31", True)
        ids = [r[0] for r in rows]
        for change in ("truncate", "slot", "extra", "negative", "type"):
            record = deepcopy(details)
            data = deepcopy(ids)
            if change == "truncate":
                data.pop()
            elif change == "slot":
                record["starts"][0][0] = 1
            elif change == "extra":
                record["steps"][0][0].append(0)
            elif change == "negative":
                data[0][0] = -3
            else:
                record["steps"][0][0][1] = True
            with self.assertRaises(ValueError):
                verify(data, record, 35, {32}, "depth31", True)
