"""Keep paired measurements useful while removing the raw question and answer text."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_native_score import fixture
from training.candidate_retention import sha_file, write_json
from training.reuse.export_attempts import checked_export, table
from training.reuse.math_panel import Item
from training.reuse.native_score import collect, draws, pairs, summary
from training.reuse.paired import export


class AttemptExport(unittest.TestCase):
    def test_original_numbering_and_native_references(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = fixture(folder, "dspine-cache")
            records, _ = collect(folder, data)
            records["sglang/dspine"][1, 0]["ids"] = [3, 9]
            data["labels"] = ["8", "9", "10", "11"]
            rows = table(records, data, 7, lambda i, ids: "correct" if ids[0] == 2 else "wrong")
            self.assertEqual(len(rows), 80)
            self.assertEqual({r["question"] for r in rows}, {9, 10, 11, 12})
            mismatch, = [r for r in rows if not r["exact"]]
            self.assertEqual((mismatch["reference"], mismatch["repeat"], mismatch["grade"]),
                             ("sglang/target", 1, "wrong"))
            self.assertEqual({x["reference"] for x in rows if x["method"].startswith("dspine-cache/")},
                             {"target-cache/serial"})
            self.assertFalse({"ids", "trace", "input_digest", "output", "uuid", "prompt"} & rows[0].keys())

    def test_recompute_and_reject_changed_scores(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = fixture(folder, "cache")
            write_json(folder/"panel.json", {"check": True})
            data.update(workload="gsm8k", overlap=sha_file(folder/"panel.json"),
                        labels=[str(i) for i in range(4)])
            write_json(folder/"requests.json", data)
            items = [Item(i, [i], str(i)) for i in range(32)]
            methods = ("target/serial", "dspine/graph-15")
            records = {k: {(r, i): dict(ids=[2, 9], order=j, seconds=.33+i,
                                        accepted=0, rounds=1) for r in (0, 1) for i in range(4)}
                       for j, k in enumerate(methods)}
            runs = {"controlled": {"slurm": "8"}}
            def grade(i, ids):
                return "correct" if i > 0 else "wrong"
            totals, measurements = summary(records, data, grade)
            files = {}
            for path, rows in [("totals.csv", totals), ("comparisons.csv", pairs(measurements, draws(4), True))]:
                (folder/path).write_text(export(rows))
                files[path] = sha_file(folder/path)
            write_json(folder/"scored.json", dict(scores=files, runs=runs))
            with (patch("training.reuse.export_attempts.collect", return_value=(records, runs)),
                  patch("training.reuse.export_attempts.grade", side_effect=lambda t, ids, e, g: grade(int(g), ids)),
                  patch("training.reuse.export_attempts.verified", return_value=items)):
                rows = list(csv.DictReader(io.StringIO(checked_export(folder, folder, folder, None))))
                self.assertEqual(sum(r["grade"] == "wrong" for r in rows), 4)
                records["target/serial"][1, 2]["seconds"] *= 2
                with self.assertRaisesRegex(ValueError, "Reported scores"):
                    checked_export(folder, folder, folder, None)
