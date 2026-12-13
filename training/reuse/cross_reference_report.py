"""Attribute changes in Compact scores to the history, reference and interaction."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .artifacts import read
from .branch_summary import COUNT, FIELDS, METRICS, PROTOCOLS, RECIPES, REGISTER, SEEDS, scores
from .cross_references import baseline, combine
from .paired import export

REVISION = "a6687658c562d5e14acdc6556c76b87d1047b6e1"


def load(lock, replay, cross):
    rows, selected = baseline(lock, replay)
    receipt = read(replay/"study.json")
    host = read(cross/"study.json")
    path = cross/"swapped.csv"
    if (host["platform"]["threads"] != 16 or
            host != dict(receipt, platform=host["platform"], changed=sorted(selected),
                         swapped=sha_file(path), release=REVISION)):
        raise ValueError("The crossed comparison uses different examples or model inputs")
    with path.open(newline="") as f:
        data = csv.DictReader(f)
        if data.fieldnames != FIELDS:
            raise ValueError("Unexpected crossed columns")
        off = [{k: v if k in ("protocol", "model") else int(v) for k, v in r.items()} for r in data]
    return combine(rows, off), off


def compare(rows, groups=COUNT, trials=REGISTER["resamples"]):
    """Resample whole groups for levels. Report counts for sparse changes."""
    index = {(r["window"], r["seed"], r["model"], r["protocol"], r["reference"]): scores(r)
             for r in rows}
    cells = [(p, q) for p in PROTOCOLS for q in PROTOCOLS]
    if (groups < 1 or len(rows) != len(index)
            or len(rows) != groups*len(SEEDS)*len(RECIPES)*len(cells)):
        raise ValueError("Incomplete or repeated state and reference combinations")
    draws = np.random.default_rng(REGISTER["seed"]).integers(0, groups, size=(trials, groups))
    weights = np.zeros((trials, groups), dtype=float)
    np.add.at(weights, (np.arange(trials)[:, None], draws), 1)
    data, levels, changes = {}, [], []
    for p, q in cells:
        for model in RECIPES:
            data[p, q, model] = np.array([[index[i, seed, model, p, q] for seed in SEEDS]
                                         for i in range(1, groups+1)])
        a, b = (data[p, q, model] for model in ("compact-read", "compact-dense"))
        paired = (a-b).mean(axis=1)
        low, high = np.quantile(weights @ paired/groups, [.025, .975], axis=0)
        for k, metric in enumerate(METRICS):
            levels.append(dict(history=p, reference=q, metric=metric, groups=groups, seeds=len(SEEDS),
                               read_sum=int(a[..., k].sum()), dense_sum=int(b[..., k].sum()),
                               difference=paired[:, k].mean(), low=low[k], high=high[k], draws=trials))
    for model in RECIPES:
        # The first letter denotes the state and the second the scoring reference.
        aa, ab, ba, bb = (data[p, q, model] for p, q in cells)
        for intervention, fixed, effect in (
                ("history", PROTOCOLS[0], ba-aa), ("history", PROTOCOLS[1], bb-ab),
                ("reference", PROTOCOLS[0], ab-aa), ("reference", PROTOCOLS[1], bb-ba),
                ("interaction", "both", bb-ba-ab+aa), ("joint", "neither", bb-aa)):
            for k, metric in enumerate(METRICS):
                z = effect[..., k]
                changes.append(dict(model=model, metric=metric, change=intervention, held_at=fixed,
                                    trials=z.size, windows_changed=int((z != 0).any(1).sum()),
                                    improved=int((z > 0).sum()), worse=int((z < 0).sum()),
                                    total=int(z.sum())))
    return dict(levels=levels, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("lock", "replay", "cross", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    merged, off = load(args.lock, args.replay, args.cross)
    tables = dict(swapped=off, **compare(merged))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        (args.out/(name+".csv")).write_text(export(table))
