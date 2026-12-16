"""Check per-path depth, duplicate prompts and accounting without CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.candidate_retention import write_json, sha_file
from training.reuse.artifacts import GPUS, digest, read
from training.reuse.horizon_benchmark import ARMS, NAMES, SERIAL, design, events
from training.reuse.horizon_score import paths, qualify, records, score
from training.reuse.native_panel import finish, make_record
from training.reuse.pilot import append
from training.reuse.verified_panel import prompt_order


def setup():
    cases = [(str(i), [i+10]) for i in range(24)]
    data = design("gsm8k", [[1], [2]], cases, "target", [9], {}, "md")
    warm = {k: dict(ids=digest([8, 5, 9])) for k in NAMES}
    info = dict(gpu=GPUS["A6000"], uuid="gpu", slurm="42", method="controlled",
                requests=digest(data), target="target", memory=100, timing_peak_bytes=42, release="abc")
    at = dict(**dict.fromkeys(ARMS, 0), full_tree_depth=12, crop_changed=1, changed_slots=3)
    checks = dict(attention=[dict(exact=32)]*20, shared=[at, at.copy()], warm={"0": warm, "1": warm})
    return data, info, checks


def examples(data):
    rows, traces = [], []
    ids = [8, 5, 9]
    for r in (0, 1):
        for i, j, k in prompt_order(data, r):
            if k == SERIAL:
                obs = dict(events=[], rounds=2, accepted=0, ids=ids)
            else:
                arm, mode = k.split("/")
                depth = ARMS[arm][1]
                if mode == "chain":
                    evt = [depth, 1, 2, 0, [5]+[8]*(depth-1), [5]+[9]*depth]
                else:
                    evt = [31, 1, 2, 0, list(range(4, 35)), [5]+[9]*31, [0]*31]
                obs = dict(events=[evt], rounds=1, accepted=1, ids=ids)
                if not r:
                    traces.append(dict(method=k, index=i, ids=ids, events=[evt]))
            rows.append(make_record(k, r, i, j, .05 if k != SERIAL else .1, ids, data, **events(k, obs)))
    return rows, traces


class Benchmark(TestCase):
    def test_paired(self):
        d, info, chk = setup()
        self.assertEqual(len(NAMES), 11)
        self.assertEqual(qualify(d, chk, info, "A6000"), [])
        chk["shared"][0]["limited"] = 1
        self.assertEqual(len(qualify(d, chk, info, "A6000")), 1)
        rows, traces = examples(d)
        values = records(d, rows)
        self.assertEqual(paths(d, values, traces)["seven/tree"]["rounds_with_alternative"], 24)
        with self.assertRaises(ValueError):
            paths(d, values, traces[1:])
        with self.assertRaises(ValueError):
            records(d, list(reversed(rows)))
        with self.assertRaises(ValueError):
            qualify(d, chk, info, "H100")
        with self.assertRaises(ValueError):
            design("mixed", [[1], [2]], [(str(i), [5]) for i in range(30)], "target", [9], {}, None)

    def test_tail(self):
        r = dict(ids=list(range(12)), events=[[15, 10, 11, 0]], rounds=1, accepted=10)
        self.assertEqual(events("fifteen/chain", r)["tail"], 3)
        with self.assertRaises(ValueError):
            events("limited/chain", r)
        d, _, _ = setup()
        rows, traces = examples(d)
        first = next(t for t in traces if t["method"] == "limited/tree")
        first["events"][0][6] = list(range(31))
        with self.assertRaises(ValueError):
            paths(d, records(d, rows), traces)

    def test_full_score(self):
        d, info, chk = setup()
        rows, traces = examples(d)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root/"controlled"
            base.mkdir()
            write_json(root/"requests.json", d)
            for name, items in (("timing", rows), ("paths", traces)):
                with (base/(name+".jsonl")).open("x") as f:
                    for row in items:
                        append(f, row)
            chk["paths"] = sha_file(base/"paths.jsonl")
            finish(base, info, chk)
            res = score(root, d, lambda i, ids: "correct" if i else "wrong", "A6000")
            self.assertTrue(res["controlled_pass"])
            self.assertEqual(len((root/"comparisons.csv").read_text().splitlines()), 111)
            chk["shared"][1]["fifteen"] = 1
            finish(base, info, chk)
            with (base/"paths.jsonl").open("a") as f:
                f.write("x")
            with self.assertRaises(ValueError):
                score(root, d, lambda i, ids: "correct", "A6000")
