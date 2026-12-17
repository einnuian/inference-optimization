"""Score all returned requests and charge every attempt to the same physical card."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import re

import numpy as np

from ..candidate_retention import sha_file
from .artifacts import read
from .compare import ratio
from .complete_math import SCRATCH, study_groups
from .joint import order_for
from .math_panel import CAP
from .paired import export
from .serving import ENGINES, comparison, plan
from .summarize import checked_lines

VALID = {"correct", "no_box", "invalid_box", "wrong", "capped"}


def study_methods(identity, checks):
    cap = identity.get("suffix_ids")
    methods = [(key, p) for key, ps in study_groups(cap) for p in ps]
    if cap is not None:
        from .narrow import ORDER_SHA
        count = checks.get("warmups", 0)
        if identity.get("vocabulary") != ORDER_SHA or type(count) is not int or count < 1:
            raise ValueError("Missing vocabulary provenance or warmup results")
        expected = {(k,p,i) for k,p in methods if "vocab-" in p for i in range(count)}
        for record in checks.get("projections", []):
            key = (record["key"], record["policy"], record["warm"])
            if key not in expected or not cap <= record["rows"] <= record["capacity"]:
                raise ValueError("Invalid or repeated projection check")
            expected.remove(key)
        if expected:
            raise ValueError("Incomplete suffix projection checks")
    return methods


def read_records(folder):
    native = read(folder/"native.json")
    if comparison(folder) != native:
        raise ValueError("Native startup checks changed")
    records = {}
    identity = None
    for key in ENGINES:
        meta = read(folder/key/"complete.json")
        identity = meta["identity"]
        records["vllm/"+key] = checked_lines(folder/key/"timing.jsonl", meta["sha256"])
    if not (folder/"controlled").is_dir():
        return identity, records
    base = folder/"controlled"
    control = read(base/"complete.json")
    if any(identity[k] != control["identity"][k] for k in
           ("uuid", "gpu", "slurm", "release", "target", "inputs", "n", "cap", "eos")):
        raise ValueError("Different cards, requests, revision or generation policy")
    if sha_file(base/"checks.json") != control["checks"]:
        raise ValueError("Missing verifier checks")
    methods = study_methods(control["identity"], read(base/"checks.json"))
    if "compact" in control["weights"]:
        methods.extend(("compact", p) for p in SCRATCH)
    if ["/".join(m) for m in methods] != control["methods"]:
        raise ValueError("Incomplete comparison")
    records.update({k: [] for k in control["methods"]})
    for row in checked_lines(base/"timing.jsonl", control["sha256"]):
        j = row["responses"][0]["index"]
        key = row["method"]
        order = order_for(methods, f"math/{j}", row["repeat"])
        if key not in control["methods"] or not 0 <= row["order"] < len(order) or \
                "/".join(order[row["order"]]) != key:
            raise ValueError("Unexpected timing order")
        records[key].append(row)
    return identity, records


def validate(rows, n, native):
    expected = {(b, r, tuple(g)) for r in (0, 1) for b in ([1, 4] if native else [1])
                for g in plan(n, r, b)}
    seconds, answers = {}, {}
    for r in rows:
        b, rep = r["batch"], r["repeat"]
        ids = tuple(x["index"] for x in r["responses"])
        s = r["seconds"]
        if (b, rep, ids) not in expected or not 0 < s < math.inf:
            raise ValueError("Duplicate, incomplete or invalid batch")
        expected.remove((b, rep, ids))
        seconds[b, rep, min(ids)] = s
        for item in r["responses"]:
            k = item["index"]
            outcome = item["outcome"]
            tokens = item["tokens"]
            if (outcome not in VALID or not 1 <= tokens <= CAP
                    or (outcome == "capped" and tokens != CAP)
                    or not re.fullmatch(r"[a-f0-9]{64}", item["output"])):
                raise ValueError("Invalid timing, stop or output representation")
            answers[b, rep, k] = (item["output"], tokens, outcome)
    if expected:
        raise ValueError("Missing requests")
    return seconds, answers


def checked_tables(identity, records):
    n = identity["n"]
    if n not in (4, 8, 16, 32) or identity["cap"] != CAP:
        raise ValueError("Wrong math comparison length")
    tables = {k: validate(rows, n, k.startswith("vllm/")) for k, rows in records.items()}
    checksums = {}
    for _, answers in tables.values():
        for (_, _, j), (h, count, outcome) in answers.items():
            if checksums.setdefault((j, h), (count, outcome)) != (count, outcome):
                raise ValueError("Identical output received different scores")
    return tables


def summarize(identity, records, trials=10000):
    n = identity["n"]
    tables = checked_tables(identity, records)
    results = []
    for method in sorted(tables):
        native = method.startswith("vllm/")
        target = "vllm/target" if native else "target/serial"
        times, answers = tables[method]
        for batch in ([1, 4] if native else [1]):
            keys = sorted(k for k in times if k[0] == batch)
            specs = sorted(k for k in answers if k[0] == batch)
            seconds = [times[k] for k in keys]
            total = sum(seconds)
            count = sum(answers[k][1] for k in specs)
            outcomes = Counter(answers[k][2] for k in specs)
            correct = outcomes["correct"]
            matches = sum(answers[k] == tables[target][1][k] for k in specs)
            serving = sum(answers[k] == tables["vllm/target"][1][k] for k in specs)
            repeat_same = sum(answers[batch, 0, j] == answers[batch, 1, j] for j in range(n))
            item = dict(job=identity["slurm"], gpu=identity["gpu"], method=method, batch=batch,
                        questions=n, attempts=len(specs), repeated=repeat_same, own_match=matches,
                        vllm_match=serving, correct=correct, wrong=outcomes["wrong"],
                        missing=outcomes["no_box"], invalid=outcomes["invalid_box"],
                        capped=outcomes["capped"], tokens=count, seconds=total,
                        tokens_per_second=count/total, gpu_seconds_per_1000=1000*total/count,
                        gpu_seconds_per_correct=total/correct if correct else "",
                        median_batch_seconds=float(np.median(seconds)),
                        p95_batch_seconds=float(np.quantile(seconds, .95)))
            references = [("own", target), ("dspark", "vllm/dspark" if native else "dspark/graph-7"),
                          ("dspine", "dspine/graph-15"), ("xpress", "xpress/graph-512"),
                          ("best_first", "dspine/graph-tree-best-shared"),
                          ("serving_dspark", "vllm/dspark"), ("serving_dflash", "vllm/dflash-author")]
            for field, ref in references:
                speed, low, high = "", "", ""
                reference_serial = "vllm/target" if ref.startswith("vllm/") else "target/serial"
                if (ref in tables and batch <= n//2 and matches == len(specs)
                        and all(k in tables[ref][1] and answers[k] == tables[ref][1][k]
                                == tables[reference_serial][1][k] for k in specs)):
                    base = [tables[ref][0][k] for k in keys]
                    cmp = ratio(seconds, base, [k[2] for k in keys], trials)
                    speed, low, high = cmp["ratio"], cmp["low"], cmp["high"]
                item.update({field+"_ratio": speed, field+"_low": low, field+"_high": high})
            results.append(item)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(export(summarize(*read_records(args.folder))), end="")


if __name__ == "__main__":
    main()
