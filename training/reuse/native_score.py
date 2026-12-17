"""Reconstruct every answer and compute paired comparisons for one physical GPU."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import numpy as np

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .joint import order_for
from .math_panel import grade, verified
from .native_engine import sgl_options, sgl_usage, vllm_config
from .native_panel import (CACHE_PROFILES, DEPTH_PROFILES, FORECAST_PROFILES, MIXED, PLUGIN,
                           RETRIEVAL_PROFILES, ROUTE_PROFILES,
                           WIDTH_PROFILES, controlled_methods, engines, groups, make_record, question_block,
                           requests, schedule)
from .paired import export
from .serving import ENGINES
from .summarize import checked_lines
from .task_cost import contrast, resamples
from .temperature import SETTINGS


def expected_checks(profile):
    controls = [(k, p) for k, ps in groups(profile) for p in ps]
    return {(k, p, i) for k, p in controls if (k, p) in SETTINGS for i in (0, 1)}


def validate_run(data, method, info, checks, *, two_slots=False, warm=None):
    paths = data["paths"]
    if (info["method"] != method or info["requests"] != digest(data)
            or info["target"] != Path(paths["target"]).name):
        raise ValueError("Requests or Qwen revision changed")
    if method == "controlled":
        expected = {k: Path(p).name for k, p in paths.items() if k != "target"}
        if data["profile"] in ("compact", "fold"):
            from .history_benchmark import CHECKPOINT, validate
            if data["compact"] != CHECKPOINT:
                raise ValueError("Unexpected Compact revision")
            expected["compact"] = CHECKPOINT
            if data["profile"] == "fold":
                from .fold_benchmark import validate_checks
                validate_checks(checks["folding"])
            else:
                validate(checks["history"])
        if data["profile"] == "scores":
            from .score_benchmark import hashes, validate
            hashes(data)
            validate(checks["scores"])
            expected.update(data["students"])
        if data["profile"] in RETRIEVAL_PROFILES:
            from .retrieval_benchmark import validate_checks, validate_hashes
            validate_hashes(data["profile"], data["students"])
            validate_checks(data["profile"], checks["retrieval"])
            expected.update(data["students"])
        if info["weights"] != expected:
            raise ValueError("Mismatched controlled checkpoint")
        if data["profile"] in CACHE_PROFILES:
            from .cache_cost import validate_checks
            validate_checks(checks)
        if data["profile"] in DEPTH_PROFILES:
            from .depth_benchmark import validate_checks
            validate_checks(checks)
        if data["profile"] in WIDTH_PROFILES:
            from .width_benchmark import validate_checks
            validate_checks(checks)
        if data["profile"] in FORECAST_PROFILES:
            from .forecast_benchmark import validate_checks
            validate_checks(checks)
        if data["profile"] in ROUTE_PROFILES:
            from .route_benchmark import validate_checks
            validate_checks(checks)
        outputs = checks["outputs"]
        if set(outputs) != {"/".join(m) for m in controlled_methods(data["profile"])}:
            raise ValueError("Incomplete warmup")
        for name, hashes in outputs.items():
            independent = name in ("target/hf", "transformers/generate", "deepspec/dspark")
            independent |= name.startswith("compact") and name.endswith("/native")
            if len(hashes) != 2 or (not independent and hashes != outputs["target/serial"]):
                raise ValueError("Controlled token check failed")
        if len(checks["routes"]) != 8 or not checks["attention32"] or len(checks["widths"]) != 2:
            raise ValueError("Missing order or attention checks")
        if len(checks["truncation"]) != (2 if "dspark" in paths else 0):
            raise ValueError("Missing truncated chain check")
        todo = expected_checks(data["profile"])
        for entry in checks["temperature"]:
            key = (entry["key"], entry["policy"], entry["warm"])
            if key not in todo:
                raise ValueError("Duplicate or unexpected search check")
            cfg = SETTINGS[key[:2]]
            if (entry["nodes"], entry["depth"], entry["divisor"]) != (cfg.nodes, cfg.depth, cfg.divisor):
                raise ValueError("Search setting changed")
            todo.remove(key)
        if todo:
            raise ValueError("Incomplete ranking checks")
        return
    family, variant = method.split("/")
    if family == "sglang":
        if (info["options"] != sgl_options(variant, paths, two_slots=two_slots) or info["plugin"] != PLUGIN
                or not re.fullmatch("[a-f0-9]{64}", info["kernel_sha"])):
            raise ValueError("Unexpected DSpine configuration")
    elif family == "vllm":
        if info["options"] != vllm_config(variant, paths)[1] or not info["patched_build"]:
            raise ValueError("Unexpected vLLM configuration")
        if (variant == "dspark-open-11"
                and not any(x["proposed"] > x["rounds"]*7 for x in checks)):
            raise ValueError("Missing evidence of the longer draft")
    else:
        raise ValueError("Unknown native engine")
    expected_prompts = data["warm"] if warm is None else warm
    if [x["input_digest"] for x in checks] != list(map(digest, expected_prompts)):
        raise ValueError("Mismatched warmup inputs")


def same_card(base, other):
    fields = ("uuid", "gpu", "host", "memory", "driver", "slurm", "release", "target", "requests")
    if any(not base.get(k) or base[k] != other.get(k) for k in fields):
        raise ValueError("Different allocation, inputs, target revision or GPU")


def usage(row, cap=None):
    method = row["method"]
    length, rounds, hits = len(row["ids"]), row["rounds"], row["accepted"]
    if (type(rounds) is not int or type(hits) is not int or min(hits, rounds) < 0
            or rounds > length or length > 1 and not method.endswith("/target") and not rounds):
        raise ValueError("Invalid round counts")
    if "proposed" in row and type(row["proposed"]) is not int:
        raise ValueError("Invalid proposal counter type")
    if method.startswith("sglang/"):
        sgl_usage(dict(spec_verify_ct=rounds, spec_num_proposed_drafts=row["proposed"],
                       spec_num_correct_drafts=hits), length, method.split("/")[1])
    elif method.startswith("vllm/"):
        width = 11 if method == "vllm/dspark-open-11" else ENGINES[method.split("/")[1]][1]
        if (not 0 <= hits <= row["proposed"] <= rounds * width or not width and rounds
                or rounds and row["proposed"] < max(rounds, width)):
            raise ValueError("Invalid proposal counts")
    elif method in ("target/serial", "target-cache/serial", "target/hf", "transformers/generate"):
        if rounds != length-1 or hits:
            raise ValueError("Invalid undrafted output")
    elif method == "deepspec/dspark":
        # Older receipts have no proposal total. DeepSpec counts hits before slicing.
        proposed = row.get("proposed", 7*rounds)
        allowance = 7 if cap is None or length == cap else 0
        if (not max(hits, rounds) <= proposed <= rounds*7
                or not length-1 <= rounds+hits <= length+allowance):
            raise ValueError("Invalid DeepSpec counts")
    elif not length-1 <= rounds+hits <= length:
        raise ValueError("Accepted positions and corrections disagree with length")


def read_process(folder, data, method, phase, timeline):
    path = folder/method
    if phase is not None:
        path = path/f"phase-{phase}"
    receipt = read(path/"complete.json")
    if sha_file(path/"checks.json") != receipt["checks"]:
        raise ValueError("Changed checks")
    info = receipt["identity"]
    validate_run(data, method, info, read(path/"checks.json"))
    rows = checked_lines(path/"timing.jsonl", receipt["sha256"])
    if data.get("mirrored"):
        if info["phase"] != phase or not 0 < info["begin_ns"] < info["end_ns"]:
            raise ValueError("Missing phase or invalid process time")
        if phase is not None and (len(rows) != data["count"] or any(x["repeat"] != phase for x in rows)):
            raise ValueError("Engine repeated a request in the wrong process")
        timeline[method, phase] = (info["begin_ns"], info["end_ns"])
    return info, rows


def validate_schedule(profile, timeline):
    runs = schedule(profile)
    if set(runs) != set(timeline):
        raise ValueError("Incomplete engine order")
    previous = 0
    for key in runs:
        start, end = timeline[key]
        if start <= previous or start >= end:
            raise ValueError("Engine order changed or processes overlapped")
        previous = end


def collect(folder, data):
    controlled = controlled_methods(data["profile"])
    names = ["/".join(m) for m in controlled]
    native = engines(data["profile"])
    records = {name: {} for name in names + native}
    identities, timeline = {}, {}
    for method in (["controlled"] if names else []) + native:
        phases = (0, 1) if data.get("mirrored") and method != "controlled" else (None,)
        rows = []
        for phase in phases:
            info, part = read_process(folder, data, method, phase, timeline)
            first = identities.setdefault(method, info)
            same_card(next(iter(identities.values())), info)
            if phase == 1:
                fields = set(info) | set(first)
                if any(info.get(k) != first.get(k) for k in fields-{"begin_ns", "end_ns", "phase"}):
                    raise ValueError("Engine identity changed across repeats")
            if method != "controlled":
                family = method.split("/")[0]
                base = identities[family+"/target"]
                for k in ("packages", "kernel_sha", "patched_build", "plugin"):
                    if info.get(k) != base.get(k):
                        raise ValueError("Native control uses different software")
            rows.extend(part)
        position = 0
        for rep in range(2):
            seq = range(data["count"]) if not rep else reversed(range(data["count"]))
            for i in seq:
                order = (["/".join(k) for k in order_for(controlled, data["labels"][i], rep)]
                         if method == "controlled" else [method])
                for j, name in enumerate(order):
                    if position >= len(rows):
                        raise ValueError("Missing methods or requests")
                    row = rows[position]
                    expected = make_record(name, rep, i, j, row["seconds"], row["ids"], data)
                    if any(row[k] != v for k, v in expected.items()):
                        raise ValueError("Request order, identity or policy changed")
                    if data.get("mirrored") and name == "deepspec/dspark" and "proposed" not in row:
                        raise ValueError("Missing DeepSpec proposal total")
                    usage(row, data["cap"])
                    records[name][rep, i] = row
                    position += 1
        if len(rows) != position:
            raise ValueError("Unexpected extra requests")
    if data.get("mirrored"):
        validate_schedule(data["profile"], timeline)
        for name, info in identities.items():
            info["intervals_ns"] = [list(timeline[key]) for key in schedule(data["profile"]) if key[0] == name]
    if data["profile"] in CACHE_PROFILES:
        from .cache_cost import validate_records
        validate_records(records, data["count"])
    if data["profile"] in DEPTH_PROFILES:
        from .depth_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] in WIDTH_PROFILES:
        from .width_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] in FORECAST_PROFILES:
        from .forecast_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] in ROUTE_PROFILES:
        from .route_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] == "scores":
        from .score_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] == "fold":
        from .fold_benchmark import validate_records
        validate_records(records, data["count"])
    if data["profile"] in RETRIEVAL_PROFILES:
        from .retrieval_benchmark import validate_records
        validate_records(records, data["profile"], data["count"])
    return records, identities


def draws(count, trials=10000):
    if count != MIXED:
        return resamples(count, 1, trials)
    rng = np.random.default_rng(20261213)
    samples = np.zeros((trials, MIXED))
    for j in range(10):
        samples[:, j::10] = rng.multinomial(3, [1/3]*3, size=trials)
    return samples


def summary(records, data, grading):
    results, metrics = [], {}
    n = data["count"]
    keys = [(rep, i) for i in range(n) for rep in (0, 1)]
    for name, pairs in records.items():
        if set(pairs) != set(keys):
            raise ValueError("Both repeats are required for every request")
        rows = [pairs[key] for key in keys]
        outputs = [digest(x["ids"]) for x in rows]
        elapsed = np.array([x["seconds"] for x in rows])
        sizes = np.array([len(x["ids"]) for x in rows])
        outcomes = [grading(i, row["ids"]) for (_, i), row in zip(keys, rows)]
        totals = Counter(outcomes)
        hits = np.array([v == "correct" for v in outcomes], dtype=int).reshape(n, 2)
        times = elapsed.reshape(n, 2).sum(1)
        sec, tokens, right = float(times.sum()), int(sizes.sum()), int(hits.sum())
        metrics[name] = ((times, hits, outputs), sizes.reshape(n, 2).sum(1))
        results.append(dict(method=name, prompts=n, attempts=2*n, seconds=sec, tokens=tokens,
                            tokens_s=tokens/sec, gpu_s_per_1000=1000*sec/tokens,
                            median_s=np.median(elapsed), p95_s=np.quantile(elapsed, .95),
                            capped=totals["capped"], correct=right if n != MIXED else "",
                            wrong=totals["wrong"] if n != MIXED else "",
                            unscorable=totals["no_box"]+totals["invalid_box"] if n != MIXED else "",
                            gpu_s_per_correct=sec/right if right else "",
                            repeat_matches=sum(outputs[j] == outputs[j+1] for j in range(0, 2*n, 2)),
                            verifier_calls=sum(x["rounds"] for x in rows) if not name.endswith("/target") else ""))
    return results, metrics


def reference(name):
    if name.startswith(("target-cache/", "dspine-cache/")):
        return "target-cache/serial"
    if name.startswith("compact") and name.endswith("/native"):
        return "target/hf"
    if name.startswith("sglang/"):
        return "sglang/target"
    if name.startswith("vllm/"):
        return "vllm/target"
    if name in ("transformers/generate", "deepspec/dspark", "target/hf"):
        return "transformers/generate"
    return "target/serial"


def pairs(metrics, weights, scored):
    rows = []
    for name, (a, emitted) in metrics.items():
        for ref, (b, baseline) in metrics.items():
            if name == ref:
                continue
            same = sum(x == y for x, y in zip(a[2], b[2]))
            exact = (a[2] == b[2] == metrics[reference(name)][0][2] == metrics[reference(ref)][0][2])
            x, y = a[0], b[0]
            latency = y.sum()/x.sum()
            rate = latency * emitted.sum()/baseline.sum()
            row = dict(method=name, reference=ref, exact_speedup=latency if exact else "",
                       time_ratio=latency, throughput_ratio=rate, saved_per_token_pct=100*(1-1/rate),
                       exact_low="", exact_high="", saved_per_token_low="", saved_per_token_high="")
            if len(weights):
                t, u, k, l = np.einsum("qi,im->mq", weights, np.column_stack([x, y, emitted, baseline]))
                if exact:
                    row["exact_low"], row["exact_high"] = np.quantile(u/t, [.025, .975])
                bounds = np.quantile(100*(1-t*l/(u*k)), [.025, .975])
                row["saved_per_token_low"], row["saved_per_token_high"] = bounds
            if scored:
                row.update(contrast(a, b, weights))
            else:
                row.update(attempts=len(a[2]), identical=same)
            rows.append(row)
    return rows


def order_effect(records, data):
    """Compare the two matched directions before pooling over repetitions."""
    n = data["count"]
    native = engines(data["profile"])
    result = []
    for name, left in records.items():
        for ref in native:
            if name == ref:
                continue
            right = records[ref]
            row = dict(method=name, reference=ref)
            for rep in (0, 1):
                tag = "forward" if rep == 0 else "reverse"
                a, b = ([r[rep, i] for i in range(n)] for r in (left, right))
                sec, base = (sum(x["seconds"] for x in seq) for seq in (a, b))
                count, other = (sum(len(x["ids"]) for x in seq) for seq in (a, b))
                row[f"identical_{tag}"] = sum(x["ids"] == y["ids"] for x, y in zip(a, b))
                row[f"seconds_{tag}"] = sec
                row[f"reference_seconds_{tag}"] = base
                row[f"time_ratio_{tag}"] = base/sec
                row[f"throughput_ratio_{tag}"] = (count/sec)/(other/base)
            row["ratio_shift_pct"] = 100*(row["time_ratio_reverse"]/row["time_ratio_forward"]-1)
            result.append(row)
    return result


def score(args):
    from transformers import AutoTokenizer
    data = read(args.out/"requests.json")
    if data != requests(args.root, args.study, data["count"], data["profile"],
                        mirrored=data.get("mirrored", False)):
        raise ValueError("Input receipt failed reconstruction")
    records, identities = collect(args.out, data)
    scored = data["workload"] == "gsm8k"
    if scored:
        tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True,
                                            trust_remote_code=False)
        items = question_block(verified(args.root, tok, args.study), data["count"])
        if data["labels"] != [str(item.index) for item in items] or data["inputs"] != [x.ids for x in items]:
            raise ValueError("Grading questions differ from timed questions")
        def grading(i, ids):
            return grade(tok, ids, data["eos"], items[i].gold)
    else:
        def grading(i, ids):
            return "stopped" if ids[-1] in data["eos"] else "capped"
    totals, measures = summary(records, data, grading)
    comparisons = pairs(measures, draws(data["count"]), scored)
    files = {}
    outputs = [("totals.csv", totals), ("comparisons.csv", comparisons)]
    if data.get("mirrored"):
        outputs.append(("order.csv", order_effect(records, data)))
    for filename, rows in outputs:
        path = args.out/filename
        path.write_text(export(rows))
        files[filename] = sha_file(path)
    write_json(args.out/"scored.json", dict(runs=identities, scores=files))
    print("SCORED", len(totals), "methods", len(comparisons), "pairs", flush=True)
