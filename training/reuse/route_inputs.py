"""Bind each counterfactual to its recorded Qwen answer and immutable draft release."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file
from .artifacts import digest, read
from .committed_grid import BATCH, RULE, checked_part, load_capture
from .cpu_quality import FROZEN
from .discount import RULES
from .full_grid import KEY, PROTOCOL, SHARDS, streams, truncate
from .greedy_states import CAP, SHARDS as PARTS, TRAIN, VALID
from .leaf_value import measure, table_moves
from .math_panel import CAP as COMPLETE
from .quality_cases import study
from .route_study import Input, analyze, checked_grid, limits, save
from .verified_arms import FIXED

GRID = "3c24f5edb87e320ceff642f80f758a6807a2d427"
MATH = "ce64e27fbcdf90ae10d39e65b8b5f479eadbee60"
PLAN = "24dbb94df5cac7432f5eb5e31702ce8fc3a11b1c9d45c33fc3b5c84cd6de53ce"
EOS = {151645, 151643}


def verified_part(part, name, n):
    receipt = read(part/"complete.json")
    log = part/name
    if receipt["sha256"] != sha_file(log):
        raise ValueError("Changed proposal log")
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    if len(rows) != n:
        raise ValueError("Incomplete proposal log")
    return receipt, rows


def load_payload(part, sha, prompt, answer):
    if sha_file(part) != sha:
        raise ValueError("Changed serialized table")
    payload = torch.load(part, map_location="cpu", weights_only=True)
    if (payload.pop("prompt"), payload.pop("answer")) != (prompt, answer):
        raise ValueError("Wrong prompt or reply")
    return payload


def math_audit(row, totals, n):
    routes = row["audit"]["routes"]
    changes = row["audit"]["departures"]
    if (set(routes) != set(RULES) or sorted(set(changes)) != changes
            or not set(changes) <= set(range(n))):
        raise ValueError("Changed audit cohort")
    for k, r in routes.items():
        c = r["calls"]
        d = r["differences"]
        if (r["table_calls"] != totals[k] or not 1 <= c < n or
                set(d) != {"scores", "candidates", "trees", "advances"} or
                any(not 0 <= z <= c for z in d.values()) or
                r["same_route"] != (d["advances"] == 0) or
                (r["same_route"] and c != totals[k])):
            raise ValueError("Inconsistent live DSpine replay")
    return dict(teacher_changes=len(changes), tokens=n, routes=routes)


def math_tables(args):
    data = study(args)
    pairs = streams(data)
    tables, audit, receipts = {}, {}, []
    for shard in range(SHARDS):
        folder = args.grids/f"part-{shard:02}"
        indices = list(range(shard, 24, SHARDS))
        rec, rows = verified_part(folder, "tables.jsonl", len(indices))
        env = rec["environment"]
        expected = dict(protocol=PROTOCOL, study=FROZEN, compact=FIXED[4608], release=MATH,
                        spine=Path(data["paths"]["dspine"]).name, threads=16)
        if rec["indices"] != indices or any(env[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected math data or checkpoint")
        receipts.append(rec)
        for i, row in zip(indices, rows, strict=True):
            x, y = pairs[i]
            if (row["index"] != i or row["prompt"] != digest(x) or row["answer"] != digest(y)
                    or row["environment"] != env or row["length"] != len(y)):
                raise ValueError("Changed order or recorded history")
            payload = load_payload(folder/f"{i:02}.pt", row["sha256"], digest(x), digest(y))
            if set(payload) != {"spine", "compact"}:
                raise ValueError("Expected both drafters")
            for k, depth in (("spine", 31), ("compact", 7)):
                t = checked_grid(payload[k], y, depth)
                for cap in (CAP, COMPLETE):
                    view = truncate(t, cap) if cap == CAP else t
                    bound = limits(view, cap)
                    tables.setdefault((k, cap), []).append(Input(i, str(i%4), bound, view))
                    if k == "spine" and cap == COMPLETE:
                        audit[i] = math_audit(row, bound, len(y))
        print("MATH", shard, len(audit), sum(r["teacher_changes"] for r in audit.values()), flush=True)
    return tables, dict(audit=audit, parts=receipts, protocol=PROTOCOL)


def math_inputs(args):
    tables, receipt = math_tables(args)
    results = []
    for (m, cap), items in tables.items():
        results.append(analyze(m, cap, sorted(items, key=lambda x: x.key)))
    return results, receipt


def single_part(folder, data, manifest, prompt_rows):
    rec, rows = verified_part(folder, "grids.jsonl", len(prompt_rows))
    signature = rec["signature"]
    expected = dict(rule=RULE, batch=BATCH, capture=digest(manifest), split=data["identity"],
                    checkpoint=FIXED[4608], key=KEY, release=GRID, threads=16)
    if (rec["count"] != len(prompt_rows) or
            any(signature[k] != v for k, v in expected.items())):
        raise ValueError("Different input capture or Compact checkpoint")
    for row, ref in zip(rows, prompt_rows, strict=True):
        if (row["signature"] != signature or row["i"] != ref["i"] or
                row["source"] != ref["sha"] or row["split"] != ref["split"]):
            raise ValueError("Different source row")
    return rec, rows


def verify_compact(row, table):
    bounds = measure(table_moves(table, (8,))[8]) if table else measure([])
    chk = Counter(row["checks"])
    if (row["bounds"] != dict(bounds) or chk["anchors"] != bounds["starts"]
            or chk["single_probes"] != bounds["starts"] or chk["direct_calls"] != bounds["checks"]
            or chk["teacher_single_changes"] != 0):
        raise ValueError("Single-prefix recovery or independent count failed")
    return limits(table, CAP)


def compact_tables(args):
    path = args.states/"inputs.json"
    if sha_file(path) != PLAN:
        raise ValueError("Unregistered 512/128 split")
    data = read(path)
    items, receipts, audit = {}, [], Counter()
    for shard in range(PARTS):
        folder = args.grids/f"part-{shard:02}"
        captures = args.states/folder.name
        base, inputs = checked_part(args.states, shard, data)
        rec, rows = single_part(folder, data, base, inputs)
        receipts.append(rec)
        for r, ref in zip(rows, inputs, strict=True):
            i = r["i"]
            prompt = data["rows"][i]
            name = f"{i:04}.pt"
            _, _, y = load_capture(captures/name, ref, prompt, EOS)
            payload = load_payload(folder/name, r["sha"], ref["prompt"], ref["answer"])
            t = checked_grid(payload, y, 7)
            bound = verify_compact(r, t)
            items[i] = Input(i, prompt["source"], bound, t)
            audit.update(r["checks"])
            audit.update(tokens=len(y), capped=int(ref["capped"]), immediate=int(len(y) == 1))
        print("COMPACT", shard, len(items), dict(audit), flush=True)
    order = [items[i] for i in range(TRAIN+VALID)]
    return order, dict(audit=dict(audit), parts=receipts, plan=PLAN,
                       training={k: sum(v.limits[k] for v in order[:TRAIN]) for k in RULES})


def compact_inputs(args):
    order, receipt = compact_tables(args)
    results = analyze("compact", CAP, order, split=(order[:TRAIN], order[TRAIN:]))
    return [results], receipt


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=("math", "compact"))
    for name in ("root", "study", "reference", "states", "grids", "out"):
        p.add_argument("--"+name, type=Path, required=name in ("root", "grids", "out"))
    args = p.parse_args()
    if ((args.cohort == "math" and (not args.study or not args.reference))
            or (args.cohort == "compact" and not args.states)):
        p.error("Missing source trajectories")
    return args


def main():
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=False)
    results, receipt = (math_inputs if args.cohort == "math" else compact_inputs)(args)
    save(args.out, results, dict(**receipt, release=os.environ["REUSE_COMMIT"],
                                 job=os.environ["SLURM_JOB_ID"], threads=torch.get_num_threads()))


if __name__ == "__main__":
    main()
