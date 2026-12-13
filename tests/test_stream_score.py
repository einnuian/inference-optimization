"""Rederive queue costs, arrival positions and native provenance from receipts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from test_paired_parity import audit
from test_stream_benchmark import example
from training.candidate_retention import write_json
from training.reuse.artifacts import digest, read
from training.reuse.native_engine import sgl_options
from training.reuse.native_panel import PLUGIN, finish, schedule
from training.reuse.pilot import append
from training.reuse.stream_benchmark import ARMS, record, sequence
from training.reuse.stream_probe import evidence
from training.reuse.stream_score import collect, summarize, validate_timing


def sample(folder, n=8, native=True):
    paths = dict(target="/target", dspine="/draft")
    data = dict(example(n), paths=paths, warm=[[3], [4]], mirrored=native,
                profile="dspine-width" if native else "width")
    for j, (method, phase) in enumerate(schedule(data["profile"])):
        dest = folder/method
        info = dict(method=method, requests=digest(data), target="target", uuid="card", memory=48,
                    driver="d", host="a", slurm="1", release="rev", gpu="L40", cuda="c", torch="t",
                    phase=phase, begin_ns=100*j+1, end_ns=100*j+90)
        if phase is not None:
            info.update(packages={"p": "1"}, kernel_sha="b"*64, plugin=PLUGIN,
                        options=sgl_options(method.split("/")[1], paths, two_slots=True))
            dest = dest/f"phase-{phase}"
            checks = [dict(input_digest=digest(x)) for x in data["warm"]]
        else:
            info.update(weights={"dspine": "draft"}, arithmetic=audit())
            checks = {k: ["a", "b", "b", "a"] for k in ARMS}
        dest.mkdir(parents=True)
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, method, phase):
                family, policy = key[-1].split("/")
                sec = 1. if family == "refill" else 2.
                ids, extra = [[1, 32] for _ in range(n)], {}
                if family == "sglang":
                    k = int(policy == "dspine")
                    extra = dict(usage=[dict(rounds=k, proposed=k*15, accepted=0)]*n)
                elif family != "transformers":
                    width = {"serial": 0, "chain": 15}.get(policy, 31)
                    rows = [(v, [[width, 0, 1, 0]]) for v in ids]
                    starts = [(i % 2, i//2) for i in range(n)]
                    extra = evidence(rows, starts, n//2, 35, {32}, policy, family == "refill")
                append(stream, record(data, key, sec, ids, extra, [sec]*n))
        with patch("time.monotonic_ns", return_value=info["end_ns"]):
            finish(dest, info, checks)
    return data


class QueueCosts(TestCase):
    def test_whole_queue_counts_and_timing(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder))
            records, info = collect(Path(folder), data)
        self.assertEqual(len(info), 5)
        grade = lambda i, ids: "correct" if i < 4 else "wrong"
        metrics, pairs, queues, outputs = summarize(records, data, grade)
        self.assertEqual((len(queues), len(outputs)), (4*17, 4*17*8))
        ref = next(x for x in metrics if x["method"] == "pairs/depth31")
        self.assertEqual((ref["seconds"], ref["answers"], ref["correct"], ref["tokens"]), (8, 32, 16, 64))
        self.assertEqual(ref["gpu_s_per_correct"], .5)
        self.assertEqual(next(x for x in outputs if x["direction"] == "reverse")["case"], 8)

        def effect(table):
            return next(x for x in table if x["method"] == "refill/depth31"
                        and x["reference"] == "pairs/depth31" and x["subset"] == "all")
        delta = effect(pairs)
        self.assertEqual((delta["exact_output_speedup"], delta["correct_saving"]), (2., .5))
        records["refill/depth31"][0, "forward"]["ids"][0][0] = 0
        result = effect(summarize(records, data, grade)[1])
        self.assertEqual((result["identical_answers"], result["exact_output_speedup"]), (31, ""))
        self.assertEqual(result["throughput_ratio"], 2.)

    def test_mixed_prompts_have_no_correctness_scores(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder), 30, False)
            records, _ = collect(Path(folder), data)
        metrics, comparisons, _, _ = summarize(records, data, None)
        self.assertTrue(all(x["answers"] == 120 and x["correct"] == x["gpu_s_per_correct"] == ""
                            for x in metrics))
        self.assertTrue(all(x["correct_saving"] == "" for x in comparisons))
        with self.assertRaises(ValueError):
            summarize(records, data, lambda *_: "correct")

    def test_missing_path_and_out_of_order_completion(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder), native=False)
            records, _ = collect(Path(folder), data)
        key = next(k for k in sequence(data, "controlled", None) if k[-1] == "refill/chain")
        for field in ("endpoint", "method", "prompts", "direction", "finish", "owner"):
            row = deepcopy(records[key[-1]][key[:2]])
            if field == "finish":
                row["finishes"][-1] /= 2
            elif field == "owner":
                row["details"]["starts"][0][0] = 1
            else:
                row[field] = "other"
            with self.assertRaises(ValueError):
                validate_timing(data, key, row)

    def test_engine_with_four_active_requests_is_rejected(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder))
            path = Path(folder)/"sglang/target/phase-0/complete.json"
            receipt = read(path)
            receipt["identity"]["options"]["max_running_requests"] = 4
            write_json(path, receipt)
            with self.assertRaisesRegex(ValueError, "configuration"):
                collect(Path(folder), data)
