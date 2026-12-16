"""Audit chain and tree behavior after both timings and retain failed comparisons."""
from __future__ import annotations

from collections import Counter
import re

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, digest, read
from .horizon_benchmark import NAMES, STUDY, events
from .horizon_graph import ARMS
from .native_panel import make_record
from .native_score import draws, pairs, summary, usage
from .paired import export
from .pilot import replay
from .summarize import checked_lines
from .tree import audit_tree
from .verified_arms import SERIAL
from .verified_panel import branches, prompt_order


def qualify(data, checks, info, gpu):
    if (data["design"] != STUDY or data["arms"] != NAMES or info["gpu"] != GPUS[gpu]
            or not info["uuid"] or not info["slurm"] or info["method"] != "controlled"
            or info["requests"] != digest(data) or info["target"] != data["paths"]["target"].split("/")[-1]
            or not 0 < info["timing_peak_bytes"] <= info["memory"]):
        raise ValueError("Unexpected GPU, input manifest, treatment list or memory measurement")
    if (len(checks["attention"]) != 20 or any(r["exact"] != 32 for r in checks["attention"])
            or len(checks["shared"]) != 2 or set(checks["warm"]) != {"0", "1"}):
        raise ValueError("Missing attention tests or common-prefix checks")
    deviations = []
    for i, r in enumerate(checks["shared"]):
        warm = checks["warm"][str(i)]
        if set(warm) != set(NAMES) or len({x["ids"] for x in warm.values()}) != 1:
            raise ValueError("Different warm-up tokens")
        if not (1 <= r["full_tree_depth"] <= 15 and 0 <= r["crop_changed"] <= 7 and
                0 <= r["changed_slots"] <= 7):
            raise ValueError("Invalid shared history check")
        for arm in ARMS:
            if not 0 <= r[arm] <= ARMS[arm][1]:
                raise ValueError("Invalid prediction differences")
            if r[arm]:
                deviations.append(dict(method=arm+"/chain", i=i, cause="warmup-direct"))
    return deviations


def records(data, rows):
    index = {k: {} for k in data["arms"]}
    expected = [(r, *args) for r in (0, 1) for args in prompt_order(data, r)]
    for row, (r, i, j, k) in zip(rows, expected, strict=True):
        basic = make_record(k, r, i, j, row["seconds"], row["ids"], data)
        if any(row[field] != v for field, v in basic.items()):
            raise ValueError("Changed request, order or method")
        usage(row, data["cap"])
        depth = 0 if k == SERIAL else ARMS[k.split("/")[0]][1]
        if (not re.fullmatch(r"[a-f0-9]{64}", row["trace"])
                or not 0 <= row["deep"] <= row["rounds"]
                or not row["deep"] <= row["tail"] <= max(depth-7, 0)*row["deep"]
                or not 7*row["deep"] + row["tail"] <= row["accepted"] <= depth*row["rounds"]
                or k == SERIAL and row["trace"] != digest([])):
            raise ValueError("Inconsistent timing counters")
        index[k][r, i] = row
    return index


def paths(data, index, audit):
    expected = {(k, i) for k in data["arms"] if k != SERIAL for i in range(data["count"])}
    stats = {k: Counter() for k in data["arms"]}
    for row in audit:
        k, i, ids, trace = row["method"], row["index"], row["ids"], row["events"]
        if (k, i) not in expected:
            raise ValueError("Repeated or extra replay")
        expected.remove((k, i))
        if k.endswith("/tree"):
            for move in trace:
                depth = [0]
                for j, parent in enumerate(move[6], 1):
                    if not 0 <= parent < j:
                        raise ValueError("Invalid ancestry")
                    depth.append(depth[parent]+1)
                if max(depth) > ARMS[k.split("/")[0]][1]:
                    raise ValueError("Tree exceeds its allowed depth")
            audit_tree(trace, ids, set(data["eos"]), data["cap"])
            stats[k].update(branches(trace))
        else:
            replay(trace, ids, set(data["eos"]), data["cap"])
        meta = events(k, dict(events=trace, rounds=len(trace), ids=ids,
                              accepted=sum(x[1] for x in trace)))
        for rep in (0, 1):
            timed = index[k][rep, i]
            if ids != timed["ids"] or any(timed[z] != v for z, v in meta.items()):
                raise ValueError("Untimed replay differs from a timed repeat")
    if expected:
        raise ValueError("Incomplete replay")
    return stats


def score(folder, data, grading, gpu):
    if read(folder/"requests.json") != data:
        raise ValueError("Incorrect requests or training inputs")
    local = folder/"controlled"
    done = read(local/"complete.json")
    if sha_file(local/"checks.json") != done["checks"]:
        raise ValueError("Changed warmup results")
    checks, info = read(local/"checks.json"), done["identity"]
    failures = qualify(data, checks, info, gpu)
    index = records(data, checked_lines(local/"timing.jsonl", done["sha256"]))
    stats = paths(data, index, checked_lines(local/"paths.jsonl", checks["paths"]))
    for i in range(data["count"]):
        baseline = index[SERIAL][0, i]["ids"]
        for name in data["arms"]:
            for rep in (0, 1):
                ids = index[name][rep, i]["ids"]
                if ids != baseline:
                    first = next((j for j, (a, b) in enumerate(zip(ids, baseline)) if a != b),
                                 min(len(ids), len(baseline)))
                    failures.append(dict(i=i, method=name, repeat=rep, position=first, cause="output"))
    totals, metrics = summary(index, data, grading)
    for row in totals:
        k = row["method"]
        rows = list(index[k].values())
        for field in ("accepted", "deep", "tail"):
            row[field] = sum(x[field] for x in rows)
        row["replayed_alternatives"] = stats[k]["rounds_with_alternative"] if k.endswith("/tree") else ""
        row["inclusive_ms_per_call"] = (1000*row["seconds"]/row["verifier_calls"]
                                        if row["verifier_calls"] else "")
    results = pairs(metrics, draws(data["count"]), data["workload"] == "gsm8k")
    files = {}
    for name, table in (("totals.csv", totals), ("comparisons.csv", results)):
        path = folder/name
        path.write_text(export(table))
        files[name] = sha_file(path)
    report = dict(identity=info, deviations=failures, controlled_pass=not failures, files=files)
    write_json(folder/"score.json", report)
    return report
