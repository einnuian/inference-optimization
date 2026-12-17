"""Check both paired receipt formats against the original emitted sequences."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_paired_score import grader, sample
from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import read
from training.reuse.paired import export
from training.reuse.paired_export import FILES, ORIGINAL, original_columns, recheck
from training.reuse.paired_score import collect, summarize_runs


def build(folder, original):
    data = sample(folder, True)
    if original:
        for receipt in folder.rglob("complete.json"):
            r = read(receipt)
            r["identity"]["release"] = ORIGINAL
            write_json(receipt, r)
    records, runs = collect(folder, data)
    summaries = summarize_runs(records, data, grader)
    files = {}
    for name, rows in zip(FILES, summaries, strict=True):
        saved = original_columns(rows) if original and name == "comparisons.csv" else rows
        (folder/name).write_text(export(saved))
        files[name] = sha_file(folder/name)
    write_json(folder/"scored.json", dict(runs=runs, scores=files))
    return data


class PairedExport(unittest.TestCase):
    def test_versioned_export_preserves_original_receipt_and_omits_text(self):
        for early in (False, True):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data = build(folder, early)
                before = {f: sha_file(f) for f in folder.rglob("*") if f.is_file()}
                result = recheck(folder, data, grader)
                self.assertEqual(before, {f: sha_file(f) for f in folder.rglob("*") if f.is_file()})
                header = result["comparisons.csv"].splitlines()[0].split(",")
                self.assertNotIn("speedup", header)
                self.assertIn("throughput_ratio", header)
                self.assertIn("exact_output_speedup", header)
                for text in result.values():
                    fields = set(text.splitlines()[0].split(","))
                    self.assertFalse(fields.intersection(("ids", "outputs", "gold", "prompts", "paths")))
                self.assertEqual(early, (folder/"comparisons.csv").read_text() != result["comparisons.csv"])

    def test_different_key_or_rehashed_table_fails(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = build(folder, True)
            with self.assertRaises(ValueError):
                recheck(folder, data, lambda i, ids: "correct")
            path = folder/"comparisons.csv"
            path.write_text(path.read_text().replace("speedup", "throughput_ratio"))
            receipt = read(folder/"scored.json")
            receipt["scores"][path.name] = sha_file(path)
            write_json(folder/"scored.json", receipt)
            with self.assertRaises(ValueError):
                recheck(folder, data, grader)
