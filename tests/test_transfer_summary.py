import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.reuse import transfer_summary as s


def example(i):
    return dict(index=i, prompt=s.digest([i]), answer=s.digest([2, 3, 4, 5]), length=4, stopped=True,
                paths={m: {p: [1, 2] for p in s.limits(d)} for m, d in s.DEPTH.items()})


def identity(rows):
    return s.digest([[r[k] for k in ("prompt", "answer", "length", "stopped")] for r in rows])


class TransferSummaryTests(unittest.TestCase):
    def test_math_check_and_de_identification(self):
        rows = [example(i) for i in range(8)]
        key = s.digest([r["answer"] for r in rows])
        with tempfile.TemporaryDirectory() as d, patch.dict(s.IDENTITY, {8: identity(rows)}), \
                patch.dict(s.EXPECTED, math=key):
            path = Path(d)
            info = dict(part="math", indices=list(range(8)), cap=s.MATH_CAP, threads=16,
                        data=s.DATA_SHA, teacher=s.TARGET, weights=s.WEIGHTS,
                        evidence={"inputs": s.MATH_INPUTS, "answers": s.MATH_RECORDS})
            (path/"inputs.json").write_text(json.dumps(info))
            file = path/"progress.jsonl"
            file.write_text("".join(json.dumps(r)+"\n" for r in rows))
            receipt = dict(inputs=s.sha_file(path/"inputs.json"), answers=key, same_answers=True,
                           sha256=s.sha_file(file))
            (path/"complete.json").write_text(json.dumps(receipt))
            counts = s.load([path])
            self.assertEqual(counts[4]["case"], 5)
            self.assertEqual(counts[4]["dspark-original"], 2)
            self.assertEqual(len(counts[0]), 21)
            self.assertTrue(all(type(v) is int for r in counts for v in r.values()))
            self.assertEqual(len(s.contrasts(counts)), 15)
            self.assertEqual(s.contrasts(counts)[1]["ties"], 8)
            file.write_text(file.read_text().replace(rows[0]["answer"], s.digest([999])))
            with self.assertRaises(ValueError):
                s.load([path])
            receipt["sha256"] = s.sha_file(file)
            (path/"complete.json").write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                s.load([path])

    def test_full_trajectory_and_source_pairing(self):
        rows = [example(i) for i in range(64)]
        parts = [(rows[::2], {"version": 1}), (rows[1::2], {"version": 1})]
        original = s.digest([[1, 2]]*64)
        with patch.dict(s.IDENTITY, {64: identity(rows)}), \
                patch.dict(s.CONTROLS, {k: original for k in s.CONTROLS}):
            for row in rows:
                row["paths"]["dspark"]["suffix"] = [3]
            with patch.object(s, "part", side_effect=parts):
                counts = s.load(["even", "odd"])
            result = s.contrasts(counts)[0]
            self.assertEqual(result["low"], result["high"])
            self.assertEqual(result["saved_pct"], 50.)
            self.assertEqual(result["fewer"], 64)
            with self.assertRaises(ValueError):
                s.pair(rows[::-1])
            rows[0]["paths"]["compact"]["branch"] = [2, 1]
            with self.assertRaisesRegex(ValueError, "trajectories"):
                s.pair(rows)
        parts[1][1]["version"] = 2
        with patch.object(s, "part", side_effect=parts), self.assertRaisesRegex(ValueError, "versions"):
            s.load(["even", "odd"])

    def test_denominator_and_panel_errors(self):
        with self.assertRaises(ValueError):
            s.contrasts([{}])
        with self.assertRaisesRegex(ValueError, "empty trajectory"):
            s.contrasts([{"dspark-original": 0, "dspark-suffix": 0}]*8)
        with self.assertRaisesRegex(ValueError, "one math"):
            s.load([])
