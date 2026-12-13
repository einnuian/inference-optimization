"""Export request times and isolated Qwen verification events without tokens or hardware IDs."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re
import statistics
import sys

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import PANEL, PANEL_SHA, read
from .paired import export
from .summarize import checked_lines
from .verify_latency import POLICIES, SCHEMES, order
from .verify_requests import METHODS, POLICIES as REQUESTS, SCHEMES_ALL, summarize


def screen(folder, receipt, policies, schemes):
    if sha_file(folder/"checks.json") != receipt["checks"] or sha_file(PANEL) != PANEL_SHA:
        raise ValueError("Changed verification checks or panel")
    source = read(PANEL)["rows"]
    prompt_ids = [source[3*i+j]["id"] for j in range(3) for i in range(10)]
    checks = read(folder/"checks.json")
    if (receipt["identity"]["target"] != TARGET or len(checks["linear"]) != 20
            or set(checks["answers"]) != {r["id"] for r in source[-2:]}):
        raise ValueError("Expected the fixed target and both warmup prompts")
    for rows in checks["answers"].values():
        if (len(rows) != len(policies)*len(schemes) or len({r["output"] for r in rows}) != 1
                or {(r["policy"], r["scheme"]) for r in rows} != {(p, s) for p in policies for s in schemes}):
            raise ValueError("Missing warmup or unequal outputs")
        for p in policies:
            if len({r["trace"] for r in rows if r["policy"] == p}) != 1:
                raise ValueError("Different verification path")
    return prompt_ids


def requests(folder, receipt):
    labels = screen(folder, receipt, REQUESTS, SCHEMES_ALL)[:10]
    if labels != receipt["labels"]:
        raise ValueError("Unexpected timing panel")
    rows = checked_lines(folder/"requests.jsonl", receipt["sha256"])
    tables = summarize(rows, labels)
    serial = {(r["prompt"], r["repeat"]): r["output"] for r in rows
              if r["policy"] == "serial" and r["scheme"] == "original"}
    for name, values in zip(("totals", "comparisons"), tables, strict=True):
        path = folder/(name+".csv")
        if sha_file(path) != receipt["files"][name] or path.read_text() != export(values):
            raise ValueError("Request summary changed")
    for i, r in enumerate(rows):
        if not all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("output", "trace")):
            raise ValueError("Invalid answer or trace digest")
        yield dict(prompt=labels.index(r["prompt"])+1, repeat=r["repeat"], order=i%len(METHODS),
                   scheme=r["scheme"], policy=r["policy"], output_tokens=r["length"], seconds=r["seconds"],
                   verifier_steps=r["rounds"], accepted=r["accepted"], stopped=int(r["stopped"]),
                   serial_same=int(r["output"] == serial[r["prompt"], r["repeat"]]))


def events(folder, receipt):
    labels = screen(folder, receipt, POLICIES, SCHEMES)
    rows = receipt["results"]
    names = {r["prompt"] for r in rows}
    if (len(names) != 6 or len(rows) != 6*len(POLICIES) or receipt["replays_per_event"] != 5
            or not names <= set(labels) or len({(r["prompt"], r["length"]) for r in rows}) != 6
            or {(r["prompt"], r["policy"]) for r in rows} != {(n, p) for n in names for p in POLICIES}):
        raise ValueError("Incomplete verification panel")
    for r in rows:
        if r["order"] != [list(p) for p in order(SCHEMES)]:
            raise ValueError("Unexpected execution order")
        for s in SCHEMES:
            values = [a[s] for a in r["timing_ms"]]
            if (any(not 0 < t < math.inf for t in values)
                    or statistics.median(values) != r["medians_ms"][s]):
                raise ValueError("Invalid verification time")
        for i, (seq, times) in enumerate(zip(r["order"], r["timing_ms"], strict=True)):
            for j, s in enumerate(seq):
                yield dict(prompt=labels.index(r["prompt"])+1, prefix_tokens=r["length"],
                           policy=r["policy"], repeat=i, order=j, scheme=s,
                           replays=receipt["replays_per_event"], ms_per_verification=times[s])


def write(folder, stream):
    receipt = read(folder/"complete.json")
    generate = events if "results" in receipt else requests
    # Validate the entire run before writing any output.
    rows = [dict(job=int(receipt["identity"]["slurm"]), **r) for r in generate(folder, receipt)]
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    write(parser.parse_args().folder, sys.stdout)
