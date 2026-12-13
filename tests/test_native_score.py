"""Check paired scoring under output drift, capping, mismatched cards and missing attempts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from training.candidate_retention import write_json
from training.reuse.artifacts import digest, read
from training.reuse.joint import order_for
from training.reuse.native_engine import sgl_options, vllm_config
from training.reuse.native_panel import (CACHE_PROFILES, DEPTH_PROFILES, FORECAST_PROFILES, ROUTE_PROFILES,
                                         WIDTH_PROFILES, PLUGIN,
                                         controlled_methods, deepspec_usage,
                                         engines, finish, make_record)
from training.reuse.native_score import collect, draws, expected_checks, pairs, summary, usage
from training.reuse.pilot import append
from training.reuse.temperature import SETTINGS


def fixture(folder, profile="joint"):
    paths = {"target": "/model/target", "dspark": "/model/dspark", "dspine": "/model/dspine",
             "xpress": "/model/xpress", "dflash-author": "/model/dflash-author"}
    if profile in CACHE_PROFILES+DEPTH_PROFILES+ROUTE_PROFILES+WIDTH_PROFILES+FORECAST_PROFILES:
        paths = {k: paths[k] for k in ("target", "dspine")}
    data = dict(profile=profile, cap=3, eos=[9], count=4, warm=[[3], [4]],
                labels=["a", "b", "c", "d"], inputs=[[i] for i in range(4)], paths=paths)
    names = controlled_methods(profile)
    for method in (["controlled"] if names else []) + engines(profile):
        dest = folder/method
        dest.mkdir(parents=True)
        info = dict(method=method, requests=digest(data), target="target", memory=100,
                    gpu="A6000", host="node", uuid="uid", slurm="11", release="release", driver="d")
        if method == "controlled":
            info.update(weights={k: Path(v).name for k, v in paths.items() if k != "target"})
            checks = dict(outputs={"/".join(m): ["a", "b"] for m in names}, routes=[1]*8,
                          attention32=[1], widths=[1, 2], truncation=[1, 2], temperature=[])
            if profile in CACHE_PROFILES:
                checks.update(cache_prefixes=[63, 2047], truncation=[])
            if profile in WIDTH_PROFILES:
                from training.reuse.width_benchmark import SETUPS
                checks.update(truncation=[], wide_attention=[[48, 20, 48], [64, 20, 64]],
                              wide_grids=[[j, p, s.depth, s.nodes, s.divisor]
                                          for j in (0, 1) for p, s in SETUPS.items()],
                              wide_routes=[dict(prefix=n, width=w, identical_rows=w, committed=k,
                                                identical_next=True)
                                           for n in (63, 2047) for w, k in ((48, 6), (64, 7))])
            if profile in FORECAST_PROFILES:
                from training.reuse.forecast_benchmark import LONG, ORDER_SHA, POLICIES, work
                from training.reuse.forecast_checks import ADVANCES, LENGTHS
                rows = []
                for n in LENGTHS:
                    for j in range(len(ADVANCES)):
                        for rule, size in POLICIES.values():
                            cols = 151936 if not j and rule != "fixed" else size
                            rows.append(dict(prefix=n, step=j, rule=rule, size=size, anchor=n+sum(ADVANCES[:j+1]),
                                             projected=cols, scores=23*cols, different=0, mean_error=0.,
                                             max_error=0., changed_sets=0, same_full_tree=True))
                setup = [dict(name=p, before=1, after=2, peak=3, seconds=.1)
                         for p in ("frequency_order", LONG, *POLICIES)]
                checks.update(truncation=[], forecast=dict(training=ORDER_SHA, prefixes=[63, 2047],
                                                           setup=setup, comparisons=rows))
            if profile in ROUTE_PROFILES:
                from training.reuse.route_benchmark import FORCED, POLICY, schedule
                steps = [dict(prefix=n, depths=schedule(FORCED)) for n in (63, 7)]
                checks.update(adaptive_prefixes=[63, 2047], truncation=[], adaptive_switch=steps)
            if profile in DEPTH_PROFILES:
                from training.reuse.depth_benchmark import TREES, features
                grids = []
                for p in TREES:
                    width, depth, divisor = features(p)
                    grids.extend(dict(prompt=j, policy=p, computed=width, depth=depth, divisor=divisor)
                                 for j in range(2))
                checks.update(depth_prefixes=[63, 2047], truncation=[], depth_grids=grids)
            for k, p, i in expected_checks(profile):
                setting = SETTINGS[k, p]
                checks["temperature"].append(dict(key=k, policy=p, warm=i, depth=setting.depth,
                                                  nodes=setting.nodes, divisor=setting.divisor))
        else:
            kind, model = method.split("/")
            if kind == "sglang":
                info.update(options=sgl_options(model, paths), packages={"v": 1}, plugin=PLUGIN,
                            kernel_sha="a"*64)
                width = 15 if model == "dspine" else 0
            else:
                width, opts = vllm_config(model, paths)
                info.update(options=opts, packages={"v": 1}, patched_build="checked")
            checks = [dict(input_digest=digest(x), proposed=width, rounds=1) for x in data["warm"]]
        with (dest/"timing.jsonl").open("x") as stream:
            for rep in (0, 1):
                for i in (range(4) if not rep else range(3, -1, -1)):
                    order = (["/".join(m) for m in order_for(names, data["labels"][i], rep)]
                             if method == "controlled" else [method])
                    for j, name in enumerate(order):
                        kw = dict(rounds=1, accepted=0)
                        if (method == "controlled" and name != "transformers/generate" and
                                profile in CACHE_PROFILES+DEPTH_PROFILES+ROUTE_PROFILES+WIDTH_PROFILES+FORECAST_PROFILES):
                            kw["trace"] = digest(name.split("/")[1])
                            if profile in WIDTH_PROFILES and name.startswith("dspine/"):
                                label = name.split("/")[1]
                                nodes = 15 if label == "graph-15" else SETUPS[label].nodes
                                kw.update(verification=[[nodes, 0, 1, 0]], trace=digest([[nodes, 0, 1, 0]]))
                            if profile in FORECAST_PROFILES and name.split("/")[1] in POLICIES:
                                label = name.split("/")[1]
                                seq = [[31, 0, 1, 0]]
                                kw.update(verification=seq, trace=digest(seq), matrix=digest(POLICIES[label][1]),
                                          **work(label, 1))
                            if profile in ROUTE_PROFILES and name == "dspine/"+POLICY:
                                kw.update(advances=[1], depths=[15], trace=digest([[31, 0, 1, 0]]))
                        if name == "deepspec/dspark":
                            kw["proposed"] = 7
                        if method != "controlled":
                            kw.update(rounds=int(bool(width)), proposed=width)
                        append(stream, make_record(name, rep, i, j, 1., [2, 9], data, **kw))
        finish(dest, info, checks)
    return data


class TestNativeScore(unittest.TestCase):
    def test_cpu_fixture(self):
        for profile in ("joint", "serving"):
            with TemporaryDirectory() as directory:
                folder = Path(directory)
                data = fixture(folder, profile)
                rows, _ = collect(folder, data)
                self.assertEqual(len(rows), len(controlled_methods(profile))+len(engines(profile)))
                self.assertTrue(all(len(v) == 8 for v in rows.values()))
                path = folder/"vllm/dspark/complete.json"
                base = read(path)
                for k in ("slurm", "release", "uuid", "host", "driver", "requests", "packages"):
                    write_json(path, base | {"identity": base["identity"] | {k: "another"}})
                    with self.assertRaises(ValueError):
                        collect(folder, data)
                write_json(path, base)
                f = folder/"vllm/dspark/timing.jsonl"
                f.write_text(f.read_text().splitlines()[0])
                with self.assertRaises(ValueError):
                    collect(folder, data)

    def test_open_extension_changes_only_width(self):
        paths = {"target": "/target", "dspark": "/dspark"}
        width, s = vllm_config("dspark", paths)
        extended, t = vllm_config("dspark-open-11", paths)
        self.assertEqual((width, extended), (7, 11))
        t["speculative_config"]["num_speculative_tokens"] = 7
        self.assertEqual(s, t)

    def test_cost_charges_failed_attempts_and_withholds_exact_ratio(self):
        base = {(r, i): dict(ids=[i, 9], seconds=2., rounds=1) for i in range(4) for r in (0, 1)}
        fast = {k: v | dict(seconds=1.) for k, v in base.items()}
        def grade(i, ids):
            return "correct" if ids == [i, 9] else "capped"
        def evaluate():
            tables = {"sglang/target": base, "sglang/dspine": fast}
            totals, units = summary(tables, dict(count=4), grade)
            row = next(x for x in pairs(units, draws(4), True) if x["method"] == "sglang/dspine")
            return totals[1], row
        totals, row = evaluate()
        self.assertEqual(row["exact_speedup"], 2)
        self.assertEqual(row["saved_per_correct_pct"], 50.)
        self.assertEqual(row["exact_low"], "")
        fast[0, 1] = dict(ids=[1, 2, 3], seconds=3., rounds=1)
        totals, row = evaluate()
        self.assertEqual(row["identical"], 7)
        self.assertEqual(row["exact_speedup"], "")
        self.assertEqual(totals["capped"], 1)
        self.assertEqual(totals["gpu_s_per_correct"], 10/7)
        self.assertEqual(row["lost"], 1)
        self.assertAlmostEqual(row["saved_per_correct_pct"], 100*(1-10/14))
        del fast[0, 1]
        with self.assertRaises(ValueError):
            evaluate()

    def test_resampling_preserves_benchmarks_and_repeats(self):
        for n, step in [(30, 10), (32, 4)]:
            w = draws(n, 500)
            self.assertEqual(w.shape, (500, n))
            for row in range(step):
                self.assertTrue(np.all(w[:, row::step].sum(1) == n//step))

    def test_usage_inconsistent(self):
        for name in ("vllm/dspark", "sglang/dspine", "target/serial", "dspine/graph-15"):
            with self.assertRaises(ValueError):
                usage(dict(method=name, rounds=1, accepted=20, proposed=7, ids=[2, 9]))

    def test_deepspec_final_block(self):
        def check(widths, hits, emitted, length, cap):
            sample = SimpleNamespace(num_output_tokens=length, verify_count=len(widths),
                                     proposal_lengths=widths, accepted_draft_lengths=hits,
                                     acceptance_lengths=emitted)
            info = deepspec_usage(sample, length, cap)
            usage(dict(method="deepspec/dspark", ids=[4]*length, **info), cap)
            return info
        self.assertEqual(check([], [], [], 1, 7)["rounds"], 0)
        self.assertEqual(check([7, 2], [2, 2], [3, 2], 6, 10)["proposed"], 9)
        self.assertEqual(check([7, 7], [2, 3], [3, 4], 8, 10)["accepted"], 5)
        self.assertEqual(check([7, 7], [2, 7], [3, 8], 4, 4)["accepted"], 9)
        for bad in [([7], [], [1], 2, 5), ([7], [8], [9], 10, 20),
                    ([7], [3], [3], 4, 4), ([3, 7], [3, 0], [3, 1], 5, 5),
                    ([7], [2], [3], 3, 5), ([7, 7], [4, 1], [5, 2], 4, 4)]:
            with self.assertRaises(ValueError):
                check(*bad)

    def test_corrupt_native_totals(self):
        row = dict(rounds=2, accepted=2, proposed=14, ids=[5, 2, 9])
        for method in ("vllm/dspark", "deepspec/dspark"):
            for changed in (dict(proposed=3.2), dict(proposed=True), dict(proposed=1),
                            dict(proposed=15), dict(accepted=15), dict(rounds=0)):
                with self.assertRaises(ValueError):
                    usage(dict(method=method, **(row|changed)), 10)
        with self.assertRaises(ValueError):
            usage(dict(method="deepspec/dspark", **row), 10)
        usage(dict(method="deepspec/dspark", **row), 3)
