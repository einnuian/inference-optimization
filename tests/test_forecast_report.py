"""Rebuild checks from advances and keep three examples per benchmark paired."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from training.candidate_retention import sha_file, write_json
from training.reuse import forecast_report as f
from training.reuse.paired import export
from training.reuse.pilot import append


def records():
    for case in range(1, 31):
        n = 106 if case < 11 else 102
        if case in (1, 11):
            n += 4 if case == 1 else 13
        for p, d in f.MODES:
            for name, k in f.scenarios(p == "historical"):
                for rule in f.LABELS:
                    steps = [1]*n
                    if (name, k) == ("combined", 32768) and case % 10 == 2:
                        steps[1] = 2
                    calls = len(f.visits(steps))
                    full = calls if name == "full" else int(name != "fixed")
                    yield dict(case=case, protocol=p, depth=d, vocabulary=name, size=k, search=rule,
                               starts=n, missing=0, changed_lists=0, calls=calls, full_calls=full,
                               projected_rows=full*151936+(calls-full)*k, advances=steps, unavailable=[])


def fake(folder, transfer):
    rows = [r for r in records() if (r["case"] > 10) == transfer]
    with (folder/"advances.jsonl").open("w") as stream:
        for r in rows:
            append(stream, r)
    slim = [{k: v for k, v in r.items() if k not in ("advances", "unavailable")} for r in rows]
    (folder/"counts.csv").write_text(export(slim))
    write_json(folder/"study.json", dict(release=f.RELEASE, platform=dict(threads=16), target=f.TARGET,
               order=f.ORDER_SHA, training=f.DATA_SHA, panel=f.PANEL_SHA, sizes=list(f.CORE),
               protocol=f.MODES, reference=f.PASS_SHA if transfer else f.TRACE_SHA,
               dspine=f.catalog()["models"]["dspine"]["revision"], samples=list(range(20 if transfer else 10)),
               counts=sha_file(folder/"counts.csv"), advances=sha_file(folder/"advances.jsonl")))
    return slim


class Analysis(unittest.TestCase):
    def test_missing_token_requires_a_correction(self):
        row = next(r for r in records() if r["vocabulary"] == "combined" and r["case"] == 2
                   and r["size"] == 32768)
        f.check(row)
        f.check(dict(row, missing=1, unavailable=[3]))
        for invalid in (dict(missing=1, unavailable=[1]), dict(missing=1, unavailable=[0]), dict(full_calls=2),
                        dict(advances=row["advances"][:-1]), dict(calls=7), dict(projected_rows=123),
                        dict(size=1024), dict(missing=2, unavailable=[3, 3])):
            with self.assertRaises(ValueError):
                f.check(dict(row, **invalid))

    def test_source_clusters_and_summary_hash(self):
        data = []
        for transfer in (False, True):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                expected = fake(root, transfer)
                subset = f.load(root, transfer)
                self.assertEqual(expected, subset)
                data.extend(subset)
                (root/"counts.csv").write_text("x")
                with self.assertRaises(ValueError):
                    f.load(root, transfer)
        result = f.effects(data)
        primary, = [r for r in result if r["primary"]]
        self.assertEqual((primary["panel"], primary["depth"], primary["search"], primary["size"]),
                         ("pooled", 23, "best", 32768))
        self.assertEqual((primary["calls"], primary["reference_calls"]), (3114, 3117))
        self.assertEqual(primary["fewer"], 3)
        # Each draw of the second benchmark always includes all three improved prompts.
        draw = np.random.default_rng(20261213).choice(10, size=(10000, 10))
        low, high = np.quantile((draw == 1).sum(1)*3/(3100+17*(draw == 0).sum(1)), [.025, .975])
        np.testing.assert_allclose([primary["low"], primary["high"]], [low, high])
        self.assertEqual(len(data), 2160)
        self.assertEqual(len(result), 288)
