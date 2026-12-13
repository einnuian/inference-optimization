"""Reproduce four-slot timings without exposing prompts, drafts or answers."""
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from test_slot_score import sample, partial
from training.candidate_retention import sha_file, write_json
from training.reuse.paired import export
from training.reuse.stream_export import CONTRASTS, FILES, allocations, recheck
from training.reuse.stream_score import collect, summarize


class TestAllocationExport(TestCase):
    def test_each_request_and_mixed_tail(self):
        for n, grading in ((8, partial), (30, None)):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data = sample(folder, n)
                records, runs = collect(folder, data)
                scores = {}
                for name, rows in zip(FILES, summarize(records, data, grading), strict=True):
                    (folder/name).write_text(export(rows))
                    scores[name] = sha_file(folder/name)
                write_json(folder/"scored.json", dict(scores=scores, runs=runs))
                files = recheck(folder, data, grading)
                self.assertEqual(set(files), {*FILES, "allocations.csv", "tail.csv"})
                entries = list(csv.DictReader(StringIO(files["allocations.csv"])))
                self.assertEqual(len(entries), n*4*len(CONTRASTS))
                self.assertTrue(all(r["same_output"] == "1" for r in entries))
                last = next(r for r in entries if r["method"] == "four_expand" and
                            r["reference"] == "four15" and r["direction"] == "reverse" and r["case"] == "1")
                self.assertEqual(int(last["arrival"]), n)
                self.assertEqual(int(last["reference_rows"]), 16)
                self.assertEqual(int(last["rows"]), 32 if n == 30 else 16)
                (folder/"comparisons.csv").write_text("changed\n")
                with self.assertRaises(ValueError):
                    recheck(folder, data, grading)

    def test_different_tokens_can_have_equal_decisions(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            records, _ = collect(folder, sample(folder))
        records["slots/two15"][1, "reverse"]["ids"][0][0] = 3
        with patch("training.reuse.stream_export.CONTRASTS", (("four15", "two15"),)):
            rows = list(allocations(records, 8))
        self.assertEqual([r["case"] for r in rows if not r["same_output"]], [8])
        self.assertTrue(all(r["same_decisions"] for r in rows))
        self.assertTrue(any(r["start"] < r["reference_start"] for r in rows))
