"""Reconstruct repeated requests, audit every tree and estimate paired GPU time."""
from __future__ import annotations

from collections import Counter
import re

from ..candidate_retention import sha_file, write_json
from . import history_benchmark as history
from . import rank31
from . import pool_gpu
from .artifacts import digest, read
from .graphdraft import GRID_CHAIN
from .math_panel import grade, verified
from .native_panel import engines, make_record, question_block
from .native_score import (draws, pairs, read_process, same_card, summary, usage,
                           validate_schedule)
from .paired import export
from .summarize import checked_lines
from .tree import audit_tree
from .verified_arms import (COHORTS, CUT, LOCAL, PADDED, SEARCH, SERIAL, names)
from .verified_panel import branches, counters, plan, prompt_order


def controlled_checks(data, info, checks):
    target = data["paths"]["target"].split("/")[-1]
    if (info["method"] != "controlled" or info["requests"] != digest(data) or info["target"] != target
            or data["arms"] != names(data["design"]) or not 0 < info["timing_peak_bytes"] <= info["memory"]):
        raise ValueError("Unexpected Qwen path, controls or memory")
    starts = [1, 48, 58, 63, 64, 65, 128, 253, 999, data["capacity"]-32]
    if ([(x["start"], x["tree"]) for x in checks["attention"]]
            != [(start, tree) for start in starts for tree in (False, True)]
            or any(x["exact"] != 32 or not 0 <= x["loss"] <= .007 for x in checks["attention"])):
        raise ValueError("Incomplete shared attention qualification")
    if set(checks["warm"]) != {"0", "1"}:
        raise ValueError("Both warmups are mandatory")
    for results in checks["warm"].values():
        if set(results) != set(data["arms"]) or len({x["ids"] for x in results.values()}) != 1:
            raise ValueError("Changed warmup output")
    if data["design"] == "pool31":
        pool_gpu.validate(checks["graphs"])
    elif data["design"] == "rank31":
        expected = [[j, p, 31, d] for j in (0, 1) for p, d in rank31.STUDY.items()]
        if checks["grids"] != expected:
            raise ValueError("Incomplete common-grid ranking check")
    elif data["design"] == "p2":
        expected = [[j, p, 31 if p in CUT else d, d] for j in (0, 1)
                    for p, d in (GRID_CHAIN | SEARCH).items()]
        if checks["grids"] != expected:
            raise ValueError("Missing search qualification")
    else:
        for key, policies in COHORTS[data["design"]].items():
            if key not in LOCAL:
                history.validate(checks[key], {p: history.RULES[p] for p in policies if p in history.RULES})


def validate_row(row, data, rep, i, j, name):
    basic = make_record(name, rep, i, j, row["seconds"], row["ids"], data)
    if any(row[field] != v for field, v in basic.items()):
        raise ValueError("Changed prompt, method or position")
    usage(row, data["cap"])
    if name in data["arms"]:
        if not re.fullmatch("[a-f0-9]{64}", row["trace"]):
            raise ValueError("Invalid trace")
        policy = name.split("/")[1]
        policy = PADDED.get(policy, policy)
        if name == SERIAL:
            depth = 0
        elif data["design"] == "rank31":
            depth = (rank31.STUDY | {"graph-15": 15, "graph-31": 31})[policy]
        elif data["design"] == "p2":
            depth = SEARCH[policy] if policy in SEARCH else int(policy.split("-")[-1])
        else:
            depth = 7
        if not (0 <= row["rounds_past15"] <= row["rounds"]
                and row["rounds_past15"] <= row["accepted_past15"] <= max(0, depth-15)*row["rounds_past15"]
                and row["accepted_past15"] <= row["accepted"] <= depth*row["rounds"]):
            raise ValueError("Invalid depth accounting")


def check_paths(rows, data, records):
    expected = {(k, i) for k in data["arms"] if "/graph-tree-" in k for i in range(data["count"])}
    result = {}
    for row in rows:
        method, i, events = row["method"], row["index"], row["events"]
        if (method, i) not in expected:
            raise ValueError("Unexpected path")
        expected.remove((method, i))
        audit_tree(events, row["ids"], set(data["eos"]), data["cap"])
        if any(e[0] != 31 for e in events):
            raise ValueError("All tree treatments must use 31 proposals")
        signature = dict(ids=row["ids"], accepted=sum(e[1] for e in events),
                         rounds=len(events), **counters(events))
        for rep in (0, 1):
            timed = records[method][rep, i]
            if any(timed[k] != v for k, v in signature.items()):
                raise ValueError("Post-timing replay changed the realized path")
        result.setdefault(method, Counter()).update(branches(events))
    if expected:
        raise ValueError("Missing path replay")
    return result


def agreement(records, data):
    deviations = []
    for i in range(data["count"]):
        gold = records[SERIAL][0, i]["ids"]
        for name in data["arms"]:
            a, b = [records[name][r, i] for r in (0, 1)]
            for rep, entry in enumerate((a, b)):
                if entry["ids"] != gold:
                    position = next((j for j, pair in enumerate(zip(entry["ids"], gold)) if pair[0] != pair[1]),
                                    min(len(gold), len(entry["ids"])))
                    deviations.append(dict(method=name, i=i, repeat=rep, position=position, cause="output"))
            for key in ("rounds", "accepted", "trace", "accepted_past15", "rounds_past15"):
                if a[key] != b[key]:
                    deviations.append(dict(method=name, i=i, cause="repeat-"+key))
            policy = name.split("/")[1]
            if policy in PADDED:
                control = records["dspine/"+PADDED[policy]]
                if any(records[name][r, i]["trace"] != control[r, i]["trace"] for r in (0, 1)):
                    deviations.append(dict(method=name, i=i, cause="padding"))
    return deviations


def collect(root, data):
    local = root/"controlled"
    done = read(local/"complete.json")
    if sha_file(local/"checks.json") != done["checks"]:
        raise ValueError("Changed controlled checks")
    checks = read(local/"checks.json")
    info = done["identity"]
    controlled_checks(data, info, checks)
    native = engines(data["profile"])
    records = {k: {} for k in data["arms"] + native}
    rows = checked_lines(local/"timing.jsonl", done["sha256"])
    expected = [(r, *args) for r in (0, 1) for args in prompt_order(data, r)]
    for row, (rep, i, j, m) in zip(rows, expected, strict=True):
        validate_row(row, data, rep, i, j, m)
        records[m][rep, i] = row
    timeline = {}
    if native:
        timeline["controlled", None] = info["begin_ns"], info["end_ns"]
        for method in native:
            for rep in (0, 1):
                meta, rows = read_process(root, data, method, rep, timeline)
                same_card(meta, info)
                indices = range(data["count"])
                for row, i in zip(rows, indices if rep == 0 else reversed(indices), strict=True):
                    validate_row(row, data, rep, i, 0, method)
                    records[method][rep, i] = row
        validate_schedule(data["profile"], timeline)
    paths = checked_lines(local/"paths.jsonl", checks["paths"])
    return records, check_paths(paths, data, records), info


def score(args):
    from transformers import AutoTokenizer
    data = read(args.out/"requests.json")
    if data != plan(args, data["design"], data["count"]):
        raise ValueError("Input receipt failed reconstruction")
    records, paths, identity = collect(args.out, data)
    deviations = agreement(records, data)
    scored = data["workload"] == "gsm8k"
    if scored:
        tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
        items = question_block(verified(args.root, tok, args.study), data["count"])
        if [x.ids for x in items] != data["inputs"]:
            raise ValueError("Changed grading inputs")
        def grading(i, ids):
            return grade(tok, ids, data["eos"], items[i].gold)
    else:
        def grading(i, ids):
            return "stopped" if ids[-1] in data["eos"] else "capped"
    totals, metrics = summary(records, data, grading)
    for row in totals:
        key = row["method"]
        attempts = records[key].values()
        calls = sum(r["rounds"] for r in attempts)
        row.update(accepted=sum(r["accepted"] for r in attempts),
                   inclusive_ms_per_round=1000*row["seconds"]/calls if calls else "",
                   accepted_past15=sum(r["accepted_past15"] for r in attempts) if key in data["arms"] else "")
        # Only the untimed replay of the first pass supplies these counts.
        for field in ("later_siblings", "rounds_with_alternative", "matches_from_alternative"):
            row["replay_"+field] = paths[key][field] if key in paths else ""
    comparisons = pairs(metrics, draws(data["count"]), scored)
    files = {}
    tables = [("totals.csv", totals), ("comparisons.csv", comparisons)]
    if data["design"] == "pool31":
        result = args.out/"controlled"
        if sha_file(result/"checks.json") != read(result/"complete.json")["checks"]:
            raise ValueError("The microtiming data changed")
        graphs = read(result/"checks.json")["graphs"]
        pool_gpu.validate(graphs)
        tables.append(("graphs.csv", graphs))
    for fn, table in tables:
        path = args.out/fn
        path.write_text(export(table))
        files[fn] = sha_file(path)
    write_json(args.out/"score.json", dict(files=files, identity=identity, deviations=deviations,
                                          controlled_pass=not deviations))
    if deviations:
        raise ValueError("Controlled agreement failed. See score.json before interpreting any speedup.")
