"""Export paired device results from complete and verified development runs."""
from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path

from .artifacts import TARGET, digest, read
from .packet_joint import unpack
from .paired import export

PROBES = ("golem-tiles-v1", "golem-private-attention-v1", "golem-wide-v1")
READOUTS = ("golem-readout-v1", "compact-grouped-head-v1")


def paired(meta, checks_sha, result):
    method = meta["method"]
    if method in PROBES:
        before, after = result["totals"]
        stats = result["end_to_end"]
        if stats["n_pairs"] != 6:
            raise ValueError("Expected six paired quartets")
        saved, lo, hi = (100-100/x for x in (stats["speedup"], *stats["speedup_ci95"]))
        calls = {r["method"]: sum(r["calls_by_live"].values()) for r in (before, after)}
    elif method in READOUTS:
        before, after = [r for r in result["totals"] if r["concurrency"] == 4 and r["method"] != "target/serial"]
        pair, = [r for r in result["comparisons"] if r["concurrency"] == 4
                 and (r["before"], r["after"]) == (before["method"], after["method"])]
        if pair["units"] != 6 or not pair["identical"] or not pair["exact_references"]:
            raise ValueError("Expected six paired groups with matching controlled tokens")
        saved, lo, hi = (pair[k] for k in ("correct_cost_saved_pct", "correct_cost_low", "correct_cost_high"))
        calls = {r["method"]: r["calls"] for r in result["stats"]["measured"] if r["concurrency"] == 4}
    else:
        raise ValueError("Unknown controlled measurement")
    if (any(before[k] != after[k] for k in ("correct", "tokens", "requests"))
            or before["requests"] != 48 or not 0 < before["correct"] <= 48 or lo > hi
            or not isclose(saved, 100*(1-after["seconds"]/before["seconds"]), abs_tol=1e-8)):
        raise ValueError("Changed answers or inconsistent saving")
    rows = []
    for i, r in enumerate((before, after)):
        if (not isclose(r["tokens_s"], r["tokens"]/r["seconds"])
                or not isclose(r["gpu_s_correct"], r["seconds"]/r["correct"])):
            raise ValueError("Rate or cost disagrees with total time")
        rows.append(dict(study=method, job=meta["slurm"], gpu=meta["gpu"], driver=meta["driver"],
                         release=meta["release"], source_checks_sha256=checks_sha,
                         method=r["method"], requests=r["requests"], unique_questions=24, concurrency=4,
                         correct=r["correct"], calls=calls[r["method"]], tokens=r["tokens"],
                         seconds=r["seconds"], tokens_s=r["tokens_s"], gpu_s_1000=1000/r["tokens_s"],
                         gpu_s_correct=r["gpu_s_correct"], correct_cost_saved_pct=saved if i else None,
                         low=lo if i else None, high=hi if i else None))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    rows, seen, config = [], set(), None
    for folder in args.folders:
        data = read(folder/"requests.json")
        meta, _, checks = unpack(folder, digest(data))
        if meta["release"] != folder.parent.name or meta["target"] != TARGET:
            raise ValueError("Changed release or Qwen revision")
        subset = {k: data[k] for k in ("count", "labels", "inputs", "cap", "eos")}
        if (data["count"] != 24 or meta["slurm"] in seen
                or config is not None and digest(config) != digest(subset)):
            raise ValueError("Changed questions or duplicate run")
        seen.add(meta["slurm"])
        config = subset
        rows.extend(paired(meta, read(folder/"complete.json")["checks"], checks["results"]))
    print(export(rows), end="")


if __name__ == "__main__":
    main()
