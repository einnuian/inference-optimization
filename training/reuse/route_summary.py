"""Compare causal DSpine schedules with fixed passes on the same recorded answers."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from ..native_export_contract import TARGET
from .adaptive_depth import schedule
from .artifacts import digest, read
from .depth_routes import DEPTHS, INPUTS, WIDTHS, validate
from .native_score import draws
from .paired import export
from .peers import catalog
from .summarize import checked_lines

# Hash the ordered triples of prompt hash, answer hash and generated length.
# The next two entries hash the 15- and 31-position controls, including every
# advance, in the earlier CPU probes 14390049, 14390050 and 14392260.
ORIGINAL = {
    "first": ("0bfb06b13b54c4a5e4b99d8e027c099d7f2845d6fab9ac9f44aa18a1b1d674b8",
              "a0d75fceb75d142613d1bcc12eb4a8300052ba3d2cb2f2f3ee3d049590c502f9",
              "c75fe396234c74c0f60294c54d0156da624c482561ac2dac76a62fb0925c6f6a"),
    "additional": ("fd2de33a4a0b5e54ea512313c34a5ccdce684c44e7ce478c49cce57b8ad5f3ef",
                   "d573ef0eafe146993dca6b19fad2589a81d8599353b1b9329e29a524d4caeb17",
                   "0b308936d21d31ad1a0004ec7809000a27227983cdcf86e34bdb307df367572d"),
    "math": ("2e9bac44d1052d02c03bab9ddc4913fa99646f37323ddd1031a9789916a12aed",
             "1de308a3909fc1a1eb7a1bbfb3b8750008bb59e7fcc4e570d05f8a5b71dc27c5",
             "cde00cdc3516f60107d7ebab281d1ca1aa24fdf1a0c44354693e08a37a82ef93")}
KEYS = tuple(f"d{d}-w{w}" for d in DEPTHS for w in WIDTHS) + ("adaptive",)


def part(folder, label):
    meta = read(folder/"complete.json")
    n, previous = INPUTS[label]
    if (meta["part"] != label or meta["teacher"] != TARGET or meta["count"] != n
            or meta["drafter"] != catalog()["models"]["dspine"]["revision"]
            or meta["reference"] != previous):
        raise ValueError("Unexpected inputs, model or reference source")
    rows = checked_lines(folder/"paths.jsonl", meta["sha256"])
    if len(rows) != n or [r["index"] for r in rows] != list(range(n)):
        raise ValueError("Missing or reordered cases")
    expected, *controls = ORIGINAL[label]
    if digest([[r[k] for k in ("prompt", "answer", "length")] for r in rows]) != expected:
        raise ValueError("Different prompt or generated continuation")
    for r in rows:
        validate(r["paths"], r["length"])
    # The earlier active-length code and this static implementation can differ
    # numerically. Report that separately from verifying the prompt and answer.
    agreement = {d: digest([r["paths"][f"d{d}-w31"] for r in rows]) == sha
                 for d, sha in zip((15, 31), controls, strict=True)}
    return rows, meta["release"], agreement


def counts(rows):
    results = []
    for i, row in enumerate(rows):
        paths = row["paths"]
        validate(paths, row["length"])
        choices = schedule(paths["adaptive"])
        results.append(dict(case=i+1, tokens=row["length"],
                            **{k: len(paths[k]) for k in KEYS},
                            short=choices.count(15), long=choices.count(23),
                            switches=sum(a != b for a, b in zip(choices, choices[1:]))))
    return results


def contrasts(rows):
    n = len(rows)
    if n not in (8, 30) or [r["case"] for r in rows] != list(range(1, n+1)):
        raise ValueError("Use the complete arithmetic or conversation panel")
    w = draws(n)
    pairs = [("d15-w31", "d23-w31"), ("d23-w31", "d31-w31"),
             ("d23-w31", "adaptive"), ("d15-w31", "adaptive")]
    pairs += [(f"d{d}-w31", f"d{d}-w{width}") for d in DEPTHS for width in (15, 47, 63)]
    # Separate the depth effect after widening from the joint change to both axes.
    pairs += [("d23-w63", "d31-w63"), ("d15-w31", "d31-w63")]
    out = []
    for ref, arm in pairs:
        a, b = (np.array([r[key] for r in rows]) for key in (ref, arm))
        if min(a.min(), b.min()) < 1:
            raise ValueError("Every reference needs a verification step")
        lo, hi = np.quantile(100*(1-(w@b)/(w@a)), [.025, .975])
        out.append(dict(reference=ref, method=arm, checks=a.sum(), new_checks=b.sum(),
                        fewer=(b < a).sum(), more=(b > a).sum(), ties=(b == a).sum(),
                        saving=100*(1-b.sum()/a.sum()), low=lo, high=hi,
                        break_even_cost_ratio=a.sum()/b.sum()))
    return out


def load(folders):
    if len(folders) not in (1, 2):
        raise ValueError("Use the math run or both mixed runs")
    expected = ("math",) if len(folders) == 1 else ("first", "additional")
    rows, releases, checks = [], set(), {}
    for label, folder in zip(expected, folders, strict=True):
        batch, release, checks[label] = part(Path(folder), label)
        rows.extend(batch)
        releases.add(release)
    if len(releases) != 1:
        raise ValueError("Changed code between parts")
    return counts(rows), checks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--contrasts", action="store_true")
    args = p.parse_args()
    rows, status = load(args.folders)
    print("Earlier verification paths reproduced", status, file=sys.stderr)
    print(export(contrasts(rows) if args.contrasts else rows), end="")
