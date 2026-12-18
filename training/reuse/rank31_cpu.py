"""Compare cutoff and ranking on the same 24 recorded answers and archived GPU run."""
from __future__ import annotations

import os

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from .best import reference
from .quality_cases import SOURCE
from .extension import visits
from .fork import progress_on_reference
from .leaf_report import paired, resample
from .paired import export
from .rank31 import CUT, FULL, SCALES, reference_scores
from .ranking_bounds import minimum
from .route_inputs import CAP, COMPLETE, arguments, math_tables
from .summarize import checked_lines
from .artifacts import read

KEYS = ("cut", "cut_half", "original", "half", "early", "late")
CONTRASTS = (("cut", "cut_half"), ("original", "half"), ("original", "early"),
             ("original", "late"), ("original", "switch"), ("original", "switch_four"),
             ("cut", "original"), ("cut_half", "half"))


def measure(x):
    scores, target = x.table["scores"], x.table["target"]
    n = len(scores)
    if not 0 < n < COMPLETE or target.shape != (n, 31):
        raise ValueError("Expected one complete 31-position proposal at each prefix")
    choices = {}
    for key, policy in zip(KEYS, SCALES, strict=True):
        depth = SCALES[policy][0]
        tree = reference(reference_scores(policy, scores), 31)
        choices[key] = progress_on_reference(tree, target[:, :depth], torch.arange(n, 0, -1)).tolist()
    calls = {k: len(visits(v)) for k, v in choices.items()}
    for name, rules in (("switch", KEYS[2:4]), ("switch_four", KEYS[2:])):
        calls[name] = minimum(list(zip(*(choices[k] for k in rules), strict=True)))
    if (any(calls[k] != x.limits[k] for k in ("original", "half"))
            or calls["switch"] != x.limits["choose_two"]
            or not x.limits["choose_shortlist"] <= calls["switch_four"] <= min(calls[k] for k in KEYS[2:])):
        raise ValueError("Inconsistent path count or impossible improvement")
    return calls


def archived(folder):
    """Pair repeats before measuring time. Account for each output path once."""
    meta = read(folder/"controlled/complete.json")
    if meta["sha256"] != SOURCE["controlled/timing.jsonl"]:
        raise ValueError("Different original A6000 measurements")
    rows = checked_lines(folder/"controlled/timing.jsonl", meta["sha256"])
    needed = {"dspine/"+v: k for v, k in zip((CUT, CUT.replace("-flex", "-t20-flex"), FULL,
              FULL.replace("-flex", "-t20-flex")), KEYS[:4], strict=True)}
    cells = {}
    for row in rows:
        if row["method"] not in needed:
            continue
        key = (row["index"], needed[row["method"]], row["repeat"])
        if key in cells:
            raise ValueError("Duplicate measurement")
        cells[key] = row
    if set(cells) != {(i, k, r) for i in range(24) for k in KEYS[:4] for r in (0, 1)}:
        raise ValueError("Missing timing record")
    results = []
    for i in range(24):
        metrics = {}
        answer = cells[i, "original", 0]["ids"]
        for key in KEYS[:4]:
            a, b = (cells[i, key, r] for r in (0, 1))
            if (a["ids"] != answer or b["ids"] != answer or a["trace"] != b["trace"]
                    or a["rounds"] != b["rounds"] or not 0 < a["rounds"] < len(answer)
                    or any(not 0 < r["seconds"] < float("inf") for r in (a, b))):
                raise ValueError("Different answers, repeated routes or invalid timing")
            metrics["gpu_"+key] = a["rounds"]
            metrics["seconds_"+key] = a["seconds"]+b["seconds"]
        results.append(metrics)
    return results


def effects(short, full, weights):
    """Resample each question jointly across the two horizons."""
    if len(short) != len(full) or len(short) != weights.shape[1]:
        raise ValueError("Unpaired questions")
    def totals(data):
        if [(x["prompt"], x["stratum"]) for x in data] != [(i, i%4) for i in range(len(data))]:
            raise ValueError("Prompt or length group changed")
        return {k: np.array([x[k] for x in data]) for k in (*KEYS, "switch", "switch_four")}
    panels = [totals(x) for x in (short, full)]
    out = []
    for a, b in CONTRASTS:
        observed, samples = [], []
        for data in panels:
            x, y = data[a], data[b]
            if (x <= 0).any() or (y <= 0).any():
                raise ValueError("Zero-call response in the math panel")
            observed.append(100*(x-y).sum()/x.sum())
            samples.append(100*(weights @ (x-y))/(weights @ x))
        difference = samples[1]-samples[0]
        low, high = np.quantile(difference, [.025, .975])
        out.append(dict(base=a, changed=b, short_pct=observed[0], full_pct=observed[1],
                        change_pp=observed[1]-observed[0], low_pp=low, high_pp=high))
    return out


def run(args):
    if args.cohort != "math":
        raise ValueError("Use the 24-question math study")
    tables, source = math_tables(args)
    gpu = archived(args.reference)
    w = resample([i%4 for i in range(24)])
    rows, results = {}, []
    for h in (CAP, COMPLETE):
        records = []
        for item in sorted(tables["spine", h], key=lambda x: x.key):
            row = dict(prompt=item.key, stratum=int(item.stratum), horizon=h, **measure(item))
            if h == COMPLETE:
                row.update(gpu[item.key])
            records.append(row)
        if len(records) != 24:
            raise ValueError("Incorrect sample count")
        rows[h] = records
        for a, b in CONTRASTS:
            x, y = ([r[k] for r in records] for k in (a, b))
            results.append(dict(horizon=h, base=a, changed=b, before=sum(x), after=sum(y), **paired(x, y, w)))
        print("RANK", h, {k: sum(x[k] for x in records) for k in KEYS}, flush=True)
    contrasts = effects(rows[CAP], rows[COMPLETE], w)
    args.out.mkdir(parents=True, exist_ok=False)
    checks = {}
    for name, table in (("first", rows[CAP]), ("complete", rows[COMPLETE]), ("pairs", results),
                        ("differences", contrasts)):
        dest = args.out/(name+".csv")
        dest.write_text(export(table))
        checks[dest.name] = sha_file(dest)
    write_json(args.out/"receipt.json", dict(files=checks, source=source, release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    run(arguments())
