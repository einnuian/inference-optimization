"""Compare training and branching on the same conversations at three fixed initializations."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .artifacts import read
from .paired import export
from .tree_comparison import BOOTSTRAP
from .width_probe import COHORTS, FEATURES, SOURCES, prior

SEEDS = (42, 43, 44)
MODELS = ("compact", "compact-adapter", "compact-dense", "compact-read")
FIELDS = ("base", "chain", "tree15", "tree31")
CHECK = "7fb0440e2a10d0b1d13a13844baea472e60c3b7c"


def originals(history, coverage):
    before = prior(history, coverage)
    return [dict(window=i, model=model, seed=seed, **before[i, COHORTS[f"retrieval-width-{seed}"][model][1]])
            for i in range(1, 257) for model in MODELS for seed in SEEDS]


def recheck(folder, original):
    receipt = read(folder/"study.json")
    hashes = {name: sha for c in COHORTS.values() for _, name, sha in c.values()}
    if (receipt["release"] != CHECK or receipt["features"] != FEATURES or receipt["source"] != SOURCES
            or receipt["checkpoints"] != hashes or receipt["platform"]["threads"] != 16
            or sha_file(folder/"paths.csv") != receipt["paths"]):
        raise ValueError("Unexpected width comparison, model or feature panel")
    previous = {(d["window"], d["model"], d["seed"]): d for d in original}
    out = []
    with (folder/"paths.csv").open() as stream:
        for r in csv.DictReader(stream):
            record = {k: (v if k == "model" else int(v)) for k, v in r.items()}
            key = record["window"], record["model"], record["seed"]
            old = previous.pop(key)
            same = int(all(record[k] == v for k, v in old.items()))
            if same != record["same_prior"] or old["length"] != record["length"]:
                raise ValueError("Earlier agreement flag or reference length changed")
            check_alternatives(record)
            out.append(record)
    if previous:
        raise ValueError("Missing models or windows")
    return out


def check_alternatives(r):
    rank, n = r["first_rank"], r["length"]
    if not 0 <= rank <= 16 or not 1 <= r["roots15"] <= 15 or not r["roots15"] <= r["roots31"] <= 16:
        raise ValueError("Invalid rank or root count")
    for first in (0, 1, 2, 4, 8):
        a, b = [r[f"tree{w}"+(f"_first{first}" if first else "")] for w in (15, 31)]
        if not 0 <= a <= b <= n:
            raise ValueError("Invalid path count")
        for k, hits in ((first or r["roots15"], a), (first or r["roots31"], b)):
            if (0 < rank <= k) != (hits > 0):
                raise ValueError("First match contradicts available first alternatives")


def matrices(rows, *, groups=256):
    indexed = {(r["window"], r["model"], r["seed"]): r for r in rows}
    keys = [(i, k, s) for i in range(1, groups+1) for k in MODELS for s in SEEDS]
    if len(rows) != len(keys) or set(indexed) != set(keys):
        raise ValueError("Use one result for each group, checkpoint and seed")
    full = "first_rank" in rows[0]
    lengths = [indexed[i, MODELS[0], SEEDS[0]]["length"] for i in range(1, groups+1)]
    if groups == 256 and sum(lengths) != 1766:
        raise ValueError("Unexpected evaluation opportunities")
    fields = list(FIELDS)
    if full:
        fields.extend(f"tree{w}_first{k}" for w in (15, 31) for k in (1, 2, 4, 8))
    for r in rows:
        n = r["length"]
        if (lengths[r["window"]-1] != n or not 1 <= n <= 7 or r["tree15"] > r["tree31"]
                or any(type(r[v]) is not int or not 0 <= r[v] <= n for v in FIELDS)
                or ("first_rank" in r) != full):
            raise ValueError("Mismatched horizon or invalid number of matches")
        if full:
            check_alternatives(r)
    arrays, summary = {}, []
    for k in MODELS:
        def matrix(f):
            return np.array([[indexed[i, k, s][f] for s in SEEDS] for i in range(1, groups+1)])
        scores = {f: matrix(f) for f in fields}
        if full:
            scores["shortlist"] = (matrix("first_rank") > 0).astype(int)
        arrays[k] = scores
        chain = scores["chain"]
        for name in fields:
            y = scores[name]
            for s, seed in enumerate(SEEDS):
                a, b = y[:, s], chain[:, s]
                summary.append(dict(model=k, method=name, seed=seed, groups=groups,
                                    possible=sum(lengths), matched=a.sum(),
                                    gain=np.maximum(a-b, 0).sum(), loss=np.maximum(b-a, 0).sum(),
                                    **{f"at_least_{j}": int((a >= j).sum()) for j in range(1, 8)}))
        scores["tree31-chain"] = scores["tree31"]-chain
        for name in fields:
            scores[name+"_initial"] = (scores[name] > 0).astype(int)
    return summary, arrays


def effects(scores, *, trials=10000):
    """Keep every seed and method together when a conversation is drawn."""
    n = len(scores[MODELS[0]]["chain"])
    draws = np.random.default_rng(BOOTSTRAP).multinomial(n, np.full(n, 1/n), size=trials)
    output = []
    lhs, rhs = "compact-read", "compact-dense"
    pairs = [(lhs, k) for k in MODELS if k != lhs]+[(rhs, "compact")]
    for a, b in pairs:
        comparisons = [(f, f) for f in scores[a]]+[("tree15", "tree31")]
        contrast = []
        for f, g in comparisons:
            x, y = scores[a][f], scores[b][g]
            delta = (x-y).mean(axis=1)
            contrast.append(delta)
            output.append(dict(model=a, reference=b, metric=f, compare=g, groups=n,
                               mean=x.mean(), reference_mean=y.mean(), difference=delta.mean(),
                               improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                               draws=trials))
        intervals = np.quantile(draws @ np.stack(contrast, axis=1)/n, [.025, .975], axis=0)
        for r, (low, high) in zip(output[-len(contrast):], intervals.T, strict=True):
            r.update(low=low, high=high)
    return output


def tables(rows, *, groups=256, trials=10000):
    summary, scores = matrices(rows, groups=groups)
    return dict(matches=summary, effects=effects(scores, trials=trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("history", "coverage", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--common", type=Path)
    args = parser.parse_args()
    data = originals(args.history, args.coverage)
    if args.common:
        data = recheck(args.common, data)
    results = tables(data)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in dict(windows=data, **results).items():
        (args.out/(name+".csv")).write_text(export(rows))
