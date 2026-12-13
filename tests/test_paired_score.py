"""Make pair-level timing and cost independently reconstructible."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_paired_parity import audit
from training.candidate_retention import write_json
from training.reuse.artifacts import digest, read
from training.reuse.native_engine import sgl_options
from training.reuse.native_panel import PLUGIN, finish, schedule
from training.reuse.paired_benchmark import ARMS, group_record, sequence
from training.reuse.paired_probe import summarize
from training.reuse.paired_score import collect, evidence, summarize_runs
from training.reuse.pilot import append


def example(name):
    mode, key = name.split("/")
    if mode == "transformers":
        return {}
    if mode == "successive":
        return dict(rounds=[1, 0], accepted=[0, 0])
    if mode == "sglang":
        m = int(key == "dspine")
        return dict(usage=[dict(rounds=m, accepted=0, proposed=15*m),
                           dict(rounds=0, accepted=0, proposed=0)])
    k = {"serial": 0, "chain": 15, "expand": 63}.get(key, 31)
    steps = [[[k, 0, 1, 0]], []]
    stats = summarize([([2, 9], steps[0]), ([9], [])], 1, 3, {9}, key, mode == "joint")
    return dict(stats=stats, steps=steps)


def sample(folder, native):
    profile = "dspine-width" if native else "width"
    paths = dict(target="/target", dspine="/draft")
    data = dict(profile=profile, cap=3, eos=[9], count=8, warm=[[3], [4]], paths=paths,
                labels=list("abcdefgh"), inputs=[[i] for i in range(8)],
                controls=list(ARMS), pairs=[[j, j+1] for j in range(0, 8, 2)], mirrored=native)
    for i, (method, phase) in enumerate(schedule(profile)):
        dest = folder/method
        info = dict(method=method, requests=digest(data), target="target", uuid="card", memory=48,
                    driver="d", host="a", slurm="1", release="rev", gpu="L40", cuda="c", torch="t",
                    phase=phase, begin_ns=100*i+1, end_ns=100*i+90)
        if phase is not None:
            info.update(packages={"p": 1}, kernel_sha="b"*64, plugin=PLUGIN,
                        options=sgl_options(method.split("/")[1], paths))
            dest = dest/f"phase-{phase}"
            checks = [dict(input_digest=digest(x)) for x in data["warm"]]
        else:
            info.update(weights={"dspine": "draft"}, arithmetic=audit())
            checks = {k: ["a", "b"] for k in ARMS}
        dest.mkdir(parents=True)
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, method, phase):
                elapsed = (1+key[1])*(1 if key[-1].startswith("joint/") else 2)
                append(stream, group_record(data, key, elapsed, [[2, 9], [9]], example(key[-1])))
        with patch("training.reuse.native_panel.time.monotonic_ns", return_value=info["end_ns"]):
            finish(dest, info, checks)
    return data


def grader(i, ids):
    return "wrong" if i == 1 else "correct"


class PairedAccounting(unittest.TestCase):
    def test_one_duration_and_all_answers_in_cost(self):
        for native in (True, False):
            with TemporaryDirectory() as tmp:
                data = sample(Path(tmp), native)
                records, runs = collect(Path(tmp), data)
                self.assertEqual(len(runs), 5 if native else 1)
                totals, pairs, ledger = summarize_runs(records, data, grader)
                self.assertEqual(len(ledger), 8*len(totals))
                a = next(x for x in totals if x["method"] == "joint/depth31")
                self.assertEqual((a["tokens"], a["seconds"], a["correct"]), (24, 20, 14))
                self.assertAlmostEqual(a["gpu_s_per_correct"], 20/14)
                b = next(x for x in pairs if x["method"] == "joint/depth31"
                         and x["reference"] == "separate/depth31")
                self.assertEqual((b["throughput_ratio_omit_min"], b["throughput_ratio_omit_max"],
                                  b["throughput_ratio"], b["exact_output_speedup"]), (2., 2., 2., 2.))
                self.assertNotIn("speedup", b)
                self.assertEqual(b["correct_saving"], .5)
                self.assertTrue(b["same_advances"])
                self.assertEqual(b["identical_answers"], 16)

    def test_changed_work_and_no_correct_answers_remain_visible(self):
        with TemporaryDirectory() as tmp:
            data = sample(Path(tmp), False)
            records, _ = collect(Path(tmp), data)
            records["joint/depth31"][0, 2]["ids"][0] = [5, 9]
            totals, pairs, _ = summarize_runs(records, data, lambda i, ids: "wrong")
            self.assertTrue(all(x["gpu_s_per_correct"] == "" for x in totals))
            b = next(x for x in pairs if x["method"] == "joint/depth31"
                     and x["reference"] == "separate/depth31")
            self.assertEqual(b["correct_saving"], "")
            self.assertFalse(b["same_advances"])
            self.assertEqual(b["identical_answers"], 15)
            self.assertEqual(b["exact_output_speedup"], "")
            self.assertEqual(b["throughput_ratio"], 2.)
            self.assertNotIn("speedup", b)

    def test_token_lengths_can_inflate_a_rate_without_finishing_earlier(self):
        with TemporaryDirectory() as tmp:
            data = sample(Path(tmp), False)
            records, _ = collect(Path(tmp), data)
            for row in records["joint/chain"].values():
                row["ids"] = [[2, 5, 9], [1, 3, 9]]
            _, pairs, _ = summarize_runs(records, data, grader)
            b = next(x for x in pairs if x["method"] == "joint/chain" and x["reference"] == "joint/serial")
            self.assertEqual(b["throughput_ratio"], 2.)
            self.assertEqual(b["correct_saving"], 0.)
            self.assertEqual(b["exact_output_speedup"], "")

    def test_reject_reordered_runs_devices_or_data(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = sample(folder, True)
            path = folder/"sglang/dspine/phase-1/complete.json"
            base = read(path)
            for changes in (dict(phase=0), dict(begin_ns=1), dict(cuda="v"),
                            dict(uuid="card2"), dict(packages={"p": 2})):
                write_json(path, base | dict(identity=base["identity"] | changes))
                with self.assertRaises(ValueError):
                    collect(folder, data)
            write_json(path, base)
            with self.assertRaises(ValueError):
                collect(folder, data | dict(pairs=data["pairs"][::-1]))
            with self.assertRaises(ValueError):
                collect(folder, data | dict(controls=data["controls"][:-1]))
            path = folder/"controlled/timing.jsonl"
            path.write_text(path.read_text()+"\n")
            with self.assertRaises(ValueError):
                collect(folder, data)

    def test_recompute_traces_and_successive_counts(self):
        data = dict(cap=3, eos=[9])
        for method in ("joint/expand", "separate/depth15", "successive/chain", "sglang/dspine"):
            row = dict(ids=[[2, 9], [9]], method=method, details=example(method))
            evidence(row, data)
            new = deepcopy(row)
            d = new["details"]
            if "stats" in d:
                d["steps"][0][0][0] = 15
            elif "usage" in d:
                d["usage"][0]["proposed"] += 1
            else:
                d["rounds"][1] += 1
            with self.assertRaises(ValueError):
                evidence(new, data)
