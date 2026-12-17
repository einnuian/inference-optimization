"""Verify panel identity and distinguish replay drift from changed inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.candidate_retention import sha_file, write_json
from training.reuse.route_summary import (INPUTS, KEYS, ORIGINAL, TARGET, catalog, contrasts, counts,
                                          digest, load, part)


def example(i):
    paths = {k: [11, 11, 11, 8] for k in KEYS}
    paths["adaptive"] = [16, 24, 1]
    return dict(index=i, prompt=str(i), answer="answer", length=42, paths=paths)


class RouteSummaryTest(unittest.TestCase):
    def test_switch_counts_and_cost_threshold(self):
        for n in (8, 30):
            values = counts([example(i) for i in range(n)])
            row = values[0]
            self.assertEqual([row[k] for k in ("short", "long", "switches")], [1, 2, 1])
            x = contrasts(values)[2]
            self.assertEqual((x["method"], x["reference"]), ("adaptive", "d23-w31"))
            self.assertEqual((x["checks"], x["new_checks"], x["fewer"]), (4*n, 3*n, n))
            self.assertEqual((x["saving"], x["low"], x["high"]), (25, 25, 25))
            self.assertAlmostEqual(x["break_even_cost_ratio"], 4/3)
            values[0]["d31-w63"] = 2
            for pair, ref in zip(contrasts(values)[-2:], ("d23-w63", "d15-w31"), strict=True):
                self.assertEqual((pair["method"], pair["reference"]), ("d31-w63", ref))
                self.assertEqual((pair["fewer"], pair["ties"], pair["new_checks"]), (1, n-1, 4*n-2))
                self.assertAlmostEqual(pair["saving"], 50/n)
            with self.assertRaises(ValueError):
                contrasts(values[:-1])
            with self.assertRaises(ValueError):
                contrasts(values[::-1])
            values[0]["d15-w31"] = 0
            with self.assertRaises(ValueError):
                contrasts(values)

    def test_invalid_depth(self):
        row = example(0)
        row["paths"]["adaptive"] = [17, 24]
        with self.assertRaises(ValueError):
            counts([row])

    def test_replay_receipts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [example(i) for i in range(8)]
            def save():
                path = folder/"paths.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                write_json(folder/"complete.json",
                           dict(part="math", reference=INPUTS["math"][1], count=8, teacher=TARGET,
                                sha256=sha_file(path), release="b"*40,
                                drafter=catalog()["models"]["dspine"]["revision"]))
            save()
            identity = digest([[r["prompt"], r["answer"], 42] for r in rows])
            steps = digest([r["paths"]["d15-w31"] for r in rows])
            with patch.dict(ORIGINAL, math=(identity, steps, steps)):
                values, agreement = load([folder])
                self.assertEqual(len(values), 8)
                self.assertEqual(agreement["math"], {15: True, 31: True})
                rows[0]["paths"]["d31-w31"] = [20, 21]
                save()
                self.assertEqual(part(folder, "math")[2], {15: True, 31: False})
                rows[1]["answer"] = "other"
                save()
                with self.assertRaises(ValueError):
                    load([folder])
                with self.assertRaises(ValueError):
                    part(folder, "additional")
