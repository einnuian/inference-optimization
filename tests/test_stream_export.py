"""Reproduce all queue results from private traces and test timing attribution."""
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from test_stream_score import sample
from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import read
from training.reuse.paired import export
from training.reuse.stream_export import FILES, changes, checked_export, recheck
from training.reuse.stream_score import collect, summarize


def correct(i, ids):
    return "correct"


def ledger(folder, n=8):
    data = sample(folder, n=n, native=n == 8)
    records, runs = collect(folder, data)
    scores = {}
    for name, rows in zip(FILES, summarize(records, data, correct if n == 8 else None), strict=True):
        (folder/name).write_text(export(rows))
        scores[name] = sha_file(folder/name)
    write_json(folder/"scored.json", dict(scores=scores, runs=runs))
    return data, records


class CheckExports(TestCase):
    def test_reconstruct_both_workloads(self):
        for n in (8, 30):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data, _ = ledger(folder, n)
                out = recheck(folder, data, correct if n == 8 else None)
            for name in FILES:
                self.assertNotIn("ids,", out[name])
            rows = list(csv.DictReader(StringIO(out["admission.csv"])))
            self.assertEqual(len(rows), 7*4*n)
            self.assertEqual({x["same_output"] for x in rows}, {"1"})
            self.assertEqual({x["same_decisions"] for x in rows}, {"1"})
            self.assertTrue(all(int(x["case"])+int(x["arrival"]) == n+1 for x in rows
                                if x["direction"] == "reverse"))

    def test_frozen_inputs_precede_any_grading(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from training.reuse.stream_export import TARGET, catalog
        from training.reuse.math_panel import CAP
        from training.reuse.artifacts import digest

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder/"panel.json", dict(token="fixed"))
            dspine = catalog()["models"]["dspine"]["revision"]
            data = dict(count=8, cap=CAP, overlap=sha_file(folder/"panel.json"), workload="gsm8k",
                        paths=dict(target=TARGET, dspine=dspine), eos=[151643, 151645],
                        inputs=[[j] for j in range(8)], labels=list(map(str, range(8))),
                        warm=[[5], [5]])
            items = [SimpleNamespace(index=j, ids=[j], gold=str(j)) for j in range(32)]
            with (patch("transformers.AutoTokenizer.from_pretrained"),
                  patch("training.reuse.stream_export.tokenize", return_value=[5]),
                  patch("training.reuse.stream_export.verified", return_value=items),
                  patch("training.reuse.stream_export.recheck") as check):
                write_json(folder/"requests.json", data)
                checked_export(folder, folder, folder, folder)
                self.assertEqual(digest(data), digest(check.call_args.args[1]))
                self.assertTrue(callable(check.call_args.args[2]))
                for field, replacement in (("inputs", data["inputs"][::-1]), ("warm", []),
                                           ("labels", data["labels"][::-1]), ("cap", 128),
                                           ("overlap", "other"), ("eos", [151645])):
                    write_json(folder/"requests.json", dict(data, **{field: replacement}))
                    with self.assertRaises(ValueError):
                        checked_export(folder, folder, folder, folder)
                check.assert_called_once()

    def test_output_and_acceptance_changes_are_distinct(self):
        with TemporaryDirectory() as tmp:
            _, records = ledger(Path(tmp))
        v = records["refill/chain"][0, "forward"]
        v["ids"][0][0] = 9
        v["details"]["steps"][1][0][1] = 1
        result = list(changes(records, 8))
        self.assertEqual([x["case"] for x in result if not x["same_output"]], [1])
        self.assertEqual([x["case"] for x in result if not x["same_decisions"]], [2])

    def test_reject_grading_disagreement_and_modified_receipts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data, _ = ledger(folder)
            with self.assertRaisesRegex(ValueError, "differs"):
                recheck(folder, data, lambda *_: "wrong")
            scores = read(folder/"scored.json")
            with (folder/"answers.csv").open("a") as stream:
                stream.write("extra,answer\n")
            scores["scores"]["answers.csv"] = sha_file(folder/"answers.csv")
            write_json(folder/"scored.json", scores)
            with self.assertRaisesRegex(ValueError, "answers.csv"):
                recheck(folder, data, correct)
            scores["runs"][0]["uuid"] = "different card"
            write_json(folder/"scored.json", scores)
            with self.assertRaisesRegex(ValueError, "ledger"):
                recheck(folder, data, correct)
            write_json(folder/"requests.json", data)
            with self.assertRaisesRegex(ValueError, "weights"):
                checked_export(folder, folder, folder, folder)
