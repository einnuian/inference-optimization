"""Validate, grade and charge each single-policy deployment separately."""
from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np

from .artifacts import digest
from .compact import Config
from .native_panel import validate_ids
from .native_score import usage
from .score_benchmark import CHAIN, GRAPH, REUSE, SOURCES
from .score_cost import boundary
from .score_deploy import DIRECT, METHODS, PASSES, SIZE, order, schedule


def check_memory(record, method, c=Config()):
    name, p = method
    data = [record[k+"_bytes"] for k in ("base", "ready", "setup_peak", "warm_peak", "resident",
                                         "request_peak", "request_reserved", "released")]
    base, ready, setup, warm, stayed, peak, reserved, _ = data
    if (not all(type(x) is int and x > 0 for x in data)
            or not max(base, ready) <= setup <= warm or not stayed <= warm
            or not stayed <= peak <= reserved):
        raise ValueError("Inconsistent memory trace")
    matrix = 2*c.width*c.vocab if name in DIRECT else 0
    buffer = (2*c.vocab+20)*c.window if name == REUSE else 0
    if (record["projection_bytes"] != matrix or record["history_bytes"] != buffer
            or (matrix and ready-base < matrix+buffer)):
        raise ValueError("Missing folded matrix or score buffer")
    for key in ("transfer", "build", "capture"):
        t = record[key+"_s"]
        used = p in GRAPH if key == "capture" else name in SOURCES
        if not math.isfinite(t) or (t <= 0 if used else t != 0):
            raise ValueError("Inconsistent deployment time")


def checked(data, blocks, rows):
    """Require one intact comparison in each scheduled position."""
    if (data["profile"] != "scores" or data["workload"] != "gsm8k"
            or data["count"] != SIZE or len(data["inputs"]) != SIZE
            or len(blocks) != PASSES*len(METHODS) or len(rows) != len(blocks)*SIZE):
        raise ValueError("Wrong panel or incomplete deployment")
    trace = {}
    for j, (rep, pos, key) in enumerate(schedule()):
        name = "/".join(key)
        m = blocks[j]
        if (m["repeat"], m["position"], m["method"]) != (rep, pos, name):
            raise ValueError("Changed deployment sequence")
        check_memory(m, key)
        if len(m["warm"]) != 2 or any(not re.fullmatch("[0-9a-f]{64}", h) for h in m["warm"]):
            raise ValueError("Missing warmup")
        tests = {}
        for k, i in enumerate(order(rep)):
            r = rows[j*SIZE+k]
            if ((r["method"], r["repeat"], r["index"], r["order"]) != (name, rep, i, k)
                    or r["input_digest"] != digest(data["inputs"][i])
                    or not math.isfinite(r["seconds"]) or r["seconds"] <= 0
                    or not re.fullmatch("[0-9a-f]{64}", r["trace"])):
                raise ValueError("Changed case, sequence or duration")
            validate_ids(r["ids"], data["cap"], data["eos"])
            usage(r, data["cap"])
            tests[i] = r
        trace[rep, name] = m, tests
    serial, common = trace[0, "target/serial"]
    for (rep, name), (meta, results) in trace.items():
        model, p = name.split("/")
        if p in ("generate", "hf", "native"):
            continue
        if meta["warm"] != serial["warm"] or any(r["ids"] != common[i]["ids"] for i, r in results.items()):
            raise ValueError("Output changed under the controlled verifier")
        controls = [trace[0, name][1]]
        if p == "fresh":
            controls.append(trace[rep, model+"/"+CHAIN][1])
        for ref in controls:
            if any(r[k] != ref[i][k] for i, r in results.items() for k in ("trace", "accepted", "rounds")):
                raise ValueError("Controlled proposal or accepted prefix changed")
    return trace


def summarize(data, blocks, rows, grade):
    trace = checked(data, blocks, rows)
    details, combined = [], []
    for method in METHODS:
        label = "/".join(method)
        direct = DIRECT.get(method[0])
        reference = direct+"/"+method[1] if direct else ""
        group = []
        for rep in range(PASSES):
            m, results = trace[rep, label]
            grades = Counter(grade(i, r["ids"]) for i, r in results.items())
            if not set(grades) <= {"correct", "wrong", "no_box", "invalid_box", "capped"}:
                raise ValueError("Unrecognized grade")
            right = grades["correct"]
            tokens = sum(len(r["ids"]) for r in results.values())
            seconds = sum(r["seconds"] for r in results.values())
            setup = m["transfer_s"]+m["build_s"]+m["capture_s"]
            charged = seconds+setup
            serial = trace[rep, "target/serial"][1]
            original = trace[0, label][1]
            record = {k: v for k, v in m.items() if k != "warm"}
            record.update(prompts=SIZE, output_tokens=tokens, correct=right, capped=grades["capped"],
                          same_as_serial=sum(v["ids"] == serial[i]["ids"] for i, v in results.items()),
                          same_as_first=sum(v["ids"] == original[i]["ids"] for i, v in results.items()),
                          setup_s=setup, seconds=seconds, gpu_s_per_1000=1000*seconds/tokens,
                          gpu_s_per_correct=seconds/right if right else "",
                          charged_s=charged, charged_s_per_1000=1000*charged/tokens,
                          charged_s_per_correct=charged/right if right else "",
                          peak_above_base_bytes=m["request_peak_bytes"]-m["base_bytes"],
                          drift_bytes=m["released_bytes"]-m["base_bytes"],
                          direct=reference, direct_first="", extra_setup_s="", saved_s="",
                          saved_after_setup_s="", first_faster_request_count="")
            if direct:
                other, control = trace[rep, reference]
                delta = setup-sum(other[k+"_s"] for k in ("transfer", "build", "capture"))
                baseline = sum(r["seconds"] for r in control.values())
                saved = baseline-seconds
                # Extrapolate only when the mean steady-state duration decreases.
                first = ""
                if saved > 0:
                    first = 1 if delta <= 0 else boundary(delta, SIZE, baseline, seconds)
                record.update(direct_first=int(other["position"] < m["position"]), extra_setup_s=delta,
                              saved_s=saved, saved_after_setup_s=saved-delta, first_faster_request_count=first)
            group.append(record)
        details.extend(group)
        stats = dict(method=label, direct=reference, deployments=PASSES, distinct_prompts=SIZE)
        for k in ("setup_s", "build_s", "capture_s", "seconds", "gpu_s_per_1000", "charged_s_per_1000",
                  "setup_peak_bytes", "request_peak_bytes", "peak_above_base_bytes", "drift_bytes"):
            values = [r[k] for r in group]
            stats.update({k+"_min": min(values), k+"_median": np.median(values), k+"_max": max(values)})
        count = sum(x["correct"] for x in group)
        stats.update(attempts=PASSES*SIZE, correct=count, output_tokens=sum(x["output_tokens"] for x in group),
                     gpu_s_per_correct=sum(x["seconds"] for x in group)/count if count else "",
                     charged_s_per_correct=sum(x["charged_s"] for x in group)/count if count else "",
                     faster_after_setup=sum(x["saved_after_setup_s"] > 0 for x in group) if direct else "")
        combined.append(stats)
    return dict(deployments=details, summary=combined)
