"""Use recorded process intervals to verify both orders on one card."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import digest, read
from training.reuse.native_panel import controlled_methods, engines, schedule
from training.reuse.native_score import collect, order_effect, validate_schedule

try:
    from test_native_score import fixture
except ImportError:
    from .test_native_score import fixture


def split_timings(folder, profile):
    data = fixture(folder, profile) | dict(mirrored=True)
    for i, (method, phase) in enumerate(schedule(profile)):
        base = folder / method
        path = base if phase is None else base / f"phase-{phase}"
        receipt = read(base/"complete.json")
        info = receipt["identity"] | dict(begin_ns=100+i*100, end_ns=150+i*100,
                                           phase=phase, requests=digest(data))
        if phase is not None:
            path.mkdir()
            write_json(path/"checks.json", read(base/"checks.json"))
            rows = [line for line in (base/"timing.jsonl").read_text().splitlines()
                    if json.loads(line)["repeat"] == phase]
            (path/"timing.jsonl").write_text("\n".join(rows)+"\n")
        write_json(path/"complete.json", dict(identity=info, checks=sha_file(path/"checks.json"),
                                               sha256=sha_file(path/"timing.jsonl")))
    return data


class EngineScheduleTests(unittest.TestCase):
    def test_balanced_orders(self):
        for profile in ("serving", "dspine", "dspark", "joint", "dspine-cache", "dspine-depth",
                        "dspine-adaptive", "dspine-width", "dspine-forecast"):
            native = engines(profile)
            order = schedule(profile)
            self.assertEqual(order[:len(native)], [(n, 0) for n in native])
            self.assertEqual(order[-len(native):], [(n, 1) for n in reversed(native)])
            self.assertEqual(order.count(("controlled", None)), int(bool(controlled_methods(profile))))
            times = {k: (idx*100+1, idx*100+100) for idx, k in enumerate(order)}
            validate_schedule(profile, times)
            times[order[-1]] = times[order[0]]
            with self.assertRaisesRegex(ValueError, "overlapped"):
                validate_schedule(profile, times)
            del times[order[-1]]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                validate_schedule(profile, times)

    def test_reject_wrong_device_order_and_engine(self):
        for profile in ("serving", "joint", "dspine", "dspark", "dspine-cache", "dspine-depth",
                        "dspine-adaptive", "dspine-width", "dspine-forecast"):
            with TemporaryDirectory() as directory:
                folder = Path(directory)
                data = split_timings(folder, profile)
                records, identities = collect(folder, data)
                name = engines(profile)[1]
                self.assertEqual(len(identities[name]["intervals_ns"]), 2)
                self.assertEqual(len(records[name]), 8)
                path = folder/name/"phase-1/complete.json"
                receipt = read(path)
                for bad in (dict(phase=0), dict(begin_ns=1), dict(uuid="other"),
                            dict(slurm="different"), dict(packages={"v": 2})):
                    write_json(path, receipt | dict(identity=receipt["identity"] | bad))
                    with self.assertRaises(ValueError):
                        collect(folder, data)
                write_json(path, receipt)
                changed = folder/name/"phase-1/timing.jsonl"
                changed.write_bytes((folder/name/"phase-0/timing.jsonl").read_bytes())
                write_json(path, receipt | dict(sha256=sha_file(changed)))
                with self.assertRaisesRegex(ValueError, "wrong process"):
                    collect(folder, data)

    def test_ratios_distinguish_length_and_time(self):
        records = {"sglang/target": {}, "sglang/dspine": {}}
        for phase in (0, 1):
            records["sglang/target"][phase, 0] = dict(ids=[1, 2], seconds=3.)
            records["sglang/dspine"][phase, 0] = dict(ids=[1, 2] if phase else [1], seconds=1.+phase)
        rows = order_effect(records, dict(profile="dspine", count=1))
        row = next(r for r in rows if r["method"] == "sglang/dspine")
        self.assertEqual(row["time_ratio_forward"], 3.)
        self.assertEqual(row["throughput_ratio_forward"], 1.5)
        self.assertEqual(row["time_ratio_reverse"], 1.5)
        self.assertEqual(row["ratio_shift_pct"], -50.)
        self.assertEqual((row["identical_forward"], row["identical_reverse"]), (0, 1))
