"""Retain a balanced first pass if the L40 development pilot runs out of time.

Every contributing prompt must have the full set of 22 measurements. Any
second pass belongs to the original paired study and stays outside this report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
from zoneinfo import ZoneInfo

import numpy as np

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL, PANEL_SHA, read
from .joint import MTP_TREES, mtp_groups, order_for
from .native_panel import validate_ids
from .paired import export
from .summarize import check, drift
from .verified_arms import FIXED

RELEASE = "81b3732d48406f43a6020df89446673dcfb91b5a"
JOB = "14454610"
SERIAL = "target/serial"
FRESH = "compact/fresh"
TREE = "compact/graph-tree-recursive-15-segments"
CHAIN = "compact/graph-7"
EOS = {151645, 151643}
SOURCE = {"controlled.sbatch": "5a5c2d5ad8397e5a9b02b617d74949dff100a97aa193157a0ba8b81c877d3531",
          "controlled.py": "2ae08414e72d8274f47d5e33e453782b35b67b442146d5018a941d3f13b564eb"}


def launch(line, path, match):
    """Link the interrupted pilot to the frozen launch command and weight files."""
    job, cwd, command, start, end, state = line.strip().split("~")
    argv = shlex.split(command)
    script = "training/reuse/controlled.sbatch"
    tail = [script, "auto", "--joint", "--mtp", "--include-local", "--compact",
            str(match), "--count", "30", "--cap", "128", "--repeats", "2"]
    directory = Path(cwd)
    if (job != JOB or state != "TIMEOUT" or end == "Unknown" or argv[0] != "sbatch"
            or argv[argv.index(script):] != tail or directory.name != RELEASE
            or directory.parent.name != "source"
            or path.resolve() != (directory.parent.parent/"runs"/RELEASE/f"L40-{JOB}-0").resolve()):
        raise ValueError("Different job, interrupted run, release or Compact path")
    launched = datetime.fromisoformat(start).replace(tzinfo=ZoneInfo("America/New_York")).timestamp()
    for name, expected in SOURCE.items():
        src = directory/"training"/"reuse"/name
        if sha_file(src) != expected or src.stat().st_mtime > launched:
            raise ValueError("Pilot loader or batch script changed")
    if any((match/name).stat().st_mtime > launched for name in ("trained.json", "selected.pt")):
        raise ValueError("Checkpoint files changed after launch")
    return dict(start=start, end=end, state=state, submit_sha256=hashlib.sha256(command.encode()).hexdigest(),
                checkpoint=FIXED[4608], source_files=SOURCE)


def methods():
    groups = mtp_groups()+[("local-dspark", ("fresh",)), ("local-dflash", ("fresh",)),
                           ("compact", ("fresh", "graph-7", *MTP_TREES))]
    return [[k, list(v)] for k, v in groups]


def panel_order():
    if sha_file(PANEL) != PANEL_SHA:
        raise ValueError("Changed pilot prompts")
    rows = read(PANEL)["rows"]
    return [rows[3*i+j]["id"] for j in range(3) for i in range(10)]


def inspect(path):
    meta = read(path/"identity.json")
    expected = dict(slurm=JOB, count=30, cap=128, repeats=2, attention="chronological", target=TARGET,
                    groups=methods(), panel=PANEL_SHA, mode="greedy-bf16-static", scope="development",
                    release=RELEASE, gpu="NVIDIA L40", interleaved=True, mtp_study=True,
                    uniform_norm=True, uniform_silu=True)
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Different pilot, checkpoint family, runtime or matrix")
    probe = read(path/"study.json")
    if (not probe["exact"] or probe["prompts"] != 10 or probe["panel"] != PANEL_SHA
            or probe["file"] != sha_file(path/"comparisons.jsonl")):
        raise ValueError("Ordered verifier qualification failed")
    return meta


def parse(raw, labels):
    order = [(k, p) for k, policies in methods() for p in policies]
    if len(order) != 22 or len(set(order)) != 22 or len(labels) != 30 or len(set(labels)) != 30:
        raise ValueError("Incorrect number of pilot arms or prompts")
    # A job may stop in the middle of a write. Count full newline-terminated records.
    lines = raw.split(b"\n")
    broken = bool(lines.pop())
    if len(lines) > 2*len(order)*len(labels):
        raise ValueError("More measurements than scheduled")
    complete = min(30, len(lines)//len(order))
    count = 10*(complete//10)
    if not count:
        raise ValueError("A balanced subset needs ten complete prompts")
    rows, sequences = [], {}
    for idx, line in enumerate(lines):
        row = json.loads(line)
        r, at = divmod(idx, 30*len(order))
        i, j = divmod(at, len(order))
        if r:
            i = 29-i
        key, p = order_for(order, labels[i], r)[j]
        if (row["key"], row["policy"], row["prompt"], row["repeat"], row["order"]) != (key, p, labels[i], r, j):
            raise ValueError("Different method, repetition, prompt or measurement order")
        check(row, 128)
        validate_ids(row["ids"], 128, EOS)
        if r or i >= count:
            continue
        method = key+"/"+p
        sequences[i, method] = row["ids"]
        rows.append(dict(index=i, source=i%10, method=method, order=j, prompt_tokens=row["prompt_tokens"],
                         tokens=row["count"], elapsed=row["seconds"], calls=row["rounds"], accepted=row["accepted"],
                         capped=int(row["ids"][-1] not in EOS)))
    for i in range(count):
        if len({x["prompt_tokens"] for x in rows if x["index"] == i}) != 1:
            raise ValueError("Different input lengths")
    for row in rows:
        i = row["index"]
        changed = drift(sequences[i, SERIAL], sequences[i, row["method"]])
        row.update(exact=int(changed is None), first_difference="" if changed is None else changed)
    audit = dict(complete=complete, balanced=count, timed=len(lines), partial_line=broken,
                 used=len(rows), excluded=len(lines)-len(rows))
    return rows, audit


def report(rows):
    n = len(rows)//22
    if n not in (10, 20, 30) or Counter(r["source"] for r in rows) != Counter({j: 22*n//10 for j in range(10)}):
        raise ValueError("The same number of prompts must come from each source")
    totals, measurements = [], {}
    for name in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == name]
        if [r["index"] for r in subset] != list(range(n)):
            raise ValueError("Missing paired request")
        sec = np.array([r["elapsed"] for r in subset])
        count, calls, exact, capped = [sum(x[k] for x in subset) for k in ("tokens", "calls", "exact", "capped")]
        totals.append(dict(method=name, prompts=n, exact=exact, capped=capped, tokens=count, calls=calls,
                           seconds=sum(sec), tokens_s=count/sum(sec), gpu_s_1000=1000*sum(sec)/count))
        if exact == n:
            measurements[name] = sec
    contrasts = []
    if n > 10:
        from .leaf_report import resample
        w = resample([i%10 for i in range(n)])
    for a, b in ((SERIAL, FRESH), (SERIAL, CHAIN), (SERIAL, TREE), (CHAIN, TREE),
                 ("local-dflash/fresh", FRESH), ("local-dspark/fresh", FRESH)):
        if not (a in measurements and b in measurements):
            continue
        x, y = measurements[a], measurements[b]
        lo = hi = ""
        if n > 10:
            elapsed = np.einsum("ij,j->i", w, x)
            lo, hi = np.quantile(100*np.einsum("ij,j->i", w, x-y)/elapsed, [.025, .975])
        contrasts.append(dict(base=a, method=b, speedup=sum(x)/sum(y), saved_pct=100*sum(x-y)/sum(x),
                              low=lo, high=hi, faster=int((y < x).sum())))
    return totals, contrasts


def repeat_sensitivity(raw):
    """Keep only whole reverse-order blocks. Evaluate each repeat on identical requests."""
    lines = raw.split(b"\n")[:-1]
    width = sum(len(rules) for _, rules in methods())
    n = ((len(lines)//width-30)//10)*10
    if n not in (10, 20, 30):
        raise ValueError("No balanced subset with both measurements")
    pairs = []
    for j in range(n):
        first, second = (29-j)*width, (30+j)*width
        cell = []
        for start in (first, second):
            rows = [json.loads(line) for line in lines[start:start+width]]
            cell.append({x["key"]+"/"+x["policy"]: x for x in rows})
        a, b = cell
        if len(a) != width or a.keys() != b.keys():
            raise ValueError("Incomplete reverse set")
        for name, x in a.items():
            y = b[name]
            if (x["prompt"] != y["prompt"] or x["prompt_tokens"] != y["prompt_tokens"]
                    or x["repeat"] != 0 or y["repeat"] != 1 or x["order"]+y["order"] != width-1):
                raise ValueError("Unpaired timing or order")
            same = x["ids"] == y["ids"] == a[SERIAL]["ids"] == b[SERIAL]["ids"]
            pairs.append(dict(index=29-j, method=name, same=same, first=x["seconds"], second=y["seconds"],
                              stable=x["rounds"] == y["rounds"]))
    def group(name):
        return [x for x in pairs if x["method"] == name]
    totals = []
    for name in sorted({x["method"] for x in pairs}):
        sample = group(name)
        totals.append(dict(method=name, prompts=n, exact=sum(r["same"] for r in sample),
                           same_calls=sum(r["stable"] for r in sample),
                           first=sum(r["first"] for r in sample), second=sum(r["second"] for r in sample)))
    return totals


def main():
    p = argparse.ArgumentParser()
    for key in ("input", "match", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    if (a.input/"receipt.json").exists():
        raise ValueError("Use the full paired scorer on a completed study")
    account = subprocess.check_output(["sacct", "-nPX", "-j", JOB, "--delimiter=~",
                                       "--format=JobID,WorkDir%400,SubmitLine%2300,Start,End,State"],
                                      text=True, env={**os.environ, "TZ": "America/New_York"})
    evidence = launch(account, a.input, a.match)
    if (read(a.match/"trained.json")["selected_sha256"] != FIXED[4608]
            or sha_file(a.match/"selected.pt") != FIXED[4608]):
        raise ValueError("Different Compact checkpoint at the specified training path")
    meta = inspect(a.input)
    path = a.input/"results.jsonl"
    before = sha_file(path)
    raw = path.read_bytes()
    rows, used = parse(raw, panel_order())
    totals, effects = report(rows)
    if before != sha_file(path) or not effects or (a.input/"receipt.json").exists():
        raise ValueError("Unstable evidence or no complete comparison")
    a.out.mkdir(parents=True, exist_ok=False)
    files = {}
    reports = [("requests", rows), ("summary", totals), ("paired", effects)]
    if used["timed"] >= 40*22:
        reports.append(("repeat", repeat_sensitivity(raw)))
    for name, data in reports:
        dest = a.out/(name+".csv")
        dest.write_text(export(data))
        files[dest.name] = sha_file(dest)
    write_json(a.out/"screen.json", dict(first_pass=True, repeated=False, records=used, gpu=meta["gpu"],
               uuid=meta["uuid"], job=JOB, source=RELEASE, sha256=before, files=files,
               launch=evidence, analysis=os.environ["REUSE_COMMIT"]))
    print("FIRST PASS", used, effects, flush=True)


if __name__ == "__main__":
    main()
