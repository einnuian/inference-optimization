"""Rebuild the context controls from verified local traces and independent evaluations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from .anchor_probe import compare, extract
from .artifacts import digest, read
from .cpu_quality import FROZEN
from .full_grid import SHARDS
from .local_reference import PANEL, WEIGHTS, compare as agreement
from .matched_calls import STEP, PROTOCOL
from .matched_pairs import ORDER, SOURCE as CHAIN_RELEASE, VIEWS, inspect
from .paired import export
from .quality_cases import SERIAL, SOURCE
from .route_inputs import verified_part
from .verified_arms import DENSE_SHA, FIXED, LOCAL

NATIVE = "effe85d4302885979f2d37f0315a7ed9f468fbfb"
HASHES = {**{k: WEIGHTS[k] for k in LOCAL}, **{f"matched-{k}": v for k, v in FIXED.items()},
          "plain-512": DENSE_SHA, "read-64": "79a1b97cd0cc3ee7e8bee1d96ebe9008ad8e726d4a64fa089a30b1807bc81e27"}


def baseline(folder):
    for name in ("requests.json", "controlled/timing.jsonl"):
        if sha_file(folder/name) != SOURCE[name]:
            raise ValueError("Expected the screened math trajectories")
    prompts = read(folder/"requests.json")["inputs"]
    ids = {}
    with (folder/"controlled/timing.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["method"] != SERIAL:
                continue
            key = r["index"], r["repeat"]
            if r["input_digest"] != digest(prompts[key[0]]) or key in ids:
                raise ValueError("Wrong input or duplicate response")
            ids[key] = r["ids"]
    if len(prompts) != 24 or len(ids) != 48 or any(ids[i, 0] != ids[i, 1] for i in range(24)):
        raise ValueError("Incomplete or unstable target outputs")
    return [(p, ids[i, 0]) for i, p in enumerate(prompts)]


def local(chains, pairs):
    probes = {k: [] for k in ORDER}
    files, subset = [], {}
    for shard in range(SHARDS):
        part = chains/f"part-{shard:02}"
        ids = list(range(shard, len(pairs), SHARDS))
        rec, rows = verified_part(part, "chains.jsonl", len(ids))
        spec = dict(study=FROZEN, release=CHAIN_RELEASE, trial=PROTOCOL, stride=STEP, hashes=HASHES, threads=16)
        if rec["indices"] != ids or any(rec["signature"][k] != v for k, v in spec.items()):
            raise ValueError("Wrong model, trial or answer order")
        files.append(sha_file(part/"complete.json"))
        for i, row in zip(ids, rows, strict=True):
            path = part/f"{i:02}.json"
            if sha_file(path) != row["sha256"] or row["signature"] != rec["signature"]:
                raise ValueError("Changed local proposal log")
            traces = read(path)
            inspect(i, *pairs[i], row, traces)
            for k in ORDER:
                probes[k].extend(extract(i, pairs[i][1], traces[k]["common"]))
            if i in PANEL:
                subset[i] = row["teacher"], {k: traces[k] for k in LOCAL}
    return files, probes, subset


def reference(native, pairs, subset):
    receipt = read(native/"complete.json")
    if (receipt["release"] != NATIVE or receipt["teacher_study"] != FROZEN or receipt["weights"] != WEIGHTS
            or receipt["threads"] != 16 or set(receipt["files"]) != set(map(str, PANEL))
            or sha_file(native/"comparison.csv") != receipt["sha256"]):
        raise ValueError("Different reference protocol, weights or results")
    totals, combined, repeats = [], {}, []
    for i in PANEL:
        prompt, answer = pairs[i]
        path = native/f"{i:02}.json"
        meta = receipt["files"][str(i)]
        if (sha_file(path) != meta["sha256"] or digest(prompt) != meta["prompt"]
                or digest(answer) != meta["answer"]):
            raise ValueError("Changed reference history")
        traces = read(path)
        if set(traces) != set(WEIGHTS):
            raise ValueError("A baseline is missing")
        for k in WEIGHTS:
            for mode in VIEWS:
                r = traces[k][mode]
                fixed = mode == "common"
                agreement_row = agreement(r["graph"], r["native"], answer, fixed)
                totals.append(dict(prompt=i, length=len(answer), model=k, mode=mode, **agreement_row))
                if k in LOCAL:
                    old = subset[i][1][k][mode]
                    diff = agreement(old, r["graph"], answer, fixed)
                    repeats.append(dict(prompt=i, model=k, mode=mode, identical_teacher=meta["teacher"]==subset[i][0],
                                        identical_proposals=old==r["graph"], **diff))
                if fixed:
                    for api in ("graph", "native"):
                        combined.setdefault(k+"/"+api, []).extend(extract(i, answer, r[api]))
    if export(totals) != (native/"comparison.csv").read_text():
        raise ValueError("Reconstructed reference totals differ")
    return combined, repeats


def main():
    parser = argparse.ArgumentParser()
    for key in ("reference", "chains", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    pairs = baseline(args.reference)
    source, methods, subset = local(args.chains, pairs)
    data = {}
    if args.native:
        extra, data["replication"] = reference(args.native, pairs, subset)
        source.append(sha_file(args.native/"complete.json"))
        methods = {k: [p for p in rows if p.question in PANEL] for k, rows in methods.items()}
        methods.update(extra)
    data["summary"], data["starts"] = compare(methods)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, rows in data.items():
        path = args.out/(key+".csv")
        path.write_text(export(rows))
        files[key] = dict(sha256=sha_file(path), rows=len(rows))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
               source=source, files=files, study=FROZEN, control=bool(args.native)))
    print(export(data["summary"]), end="")


if __name__ == "__main__":
    main()
