"""Analyze the frozen first-eight comparison without counting seeds as independent groups."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .artifacts import read
from .branch_confirm import LOCK_RELEASE, MODELS, PROTOCOLS, WEIGHTS
from .branch_panel import COUNT, REGISTER
from .first_choices import FIRST, SIZES
from .paired import export
from .width_report import MODELS as RECIPES, SEEDS, check_alternatives

LOCK = "e22c885836a46dce42d6c25f028e9d7ad3d04b6a729578189d5ecf077a8a6f44"
RELEASE = "ab9ff81db73c7ca8e2438ff4b1231170f7c319b2"
FIRST_K = (*FIRST, 16)
METRICS = tuple(f"first{k}" for k in FIRST_K) + ("chain", "tree15", "tree31")
PRIMARY = (REGISTER["inputs"], "compact-read", "compact-dense", "first8")
FIELDS = ["window", "protocol", "model", "seed", "same_reference", "common",
          "length", "base", "chain", "first_rank"]
for width in SIZES:
    FIELDS.extend([f"roots{width}", f"tree{width}", *(f"tree{width}_first{k}" for k in FIRST)])


def verified(panel, replay):
    """Use the dated registration, model bytes and original replay measurements."""
    lock = read(panel/"panel.json")
    if (sha_file(panel/"panel.json") != LOCK or lock.pop("release") != LOCK_RELEASE
            or lock["register"] != REGISTER or REGISTER["seeds"] != list(SEEDS)):
        raise ValueError("Unexpected registered comparison")
    lock.pop("members")
    note = read(replay/"study.json")
    path = replay/"matches.csv"
    if (note.pop("platform")["threads"] != 16 or
            note != dict(lock, release=RELEASE, lock=LOCK, weights=WEIGHTS, matches=sha_file(path))):
        raise ValueError("Replay inputs, fitted weights or measurements changed")
    with path.open(newline="") as stream:
        table = csv.DictReader(stream)
        if table.fieldnames != FIELDS:
            raise ValueError("Unknown measurement fields")
        return [{k: v if k in ("protocol", "model") else int(v) for k, v in r.items()} for r in table]


def checked(rows, groups):
    expected = [(i, p, m, s) for i in range(1, groups+1)
                for p in PROTOCOLS for m, s in MODELS.values()]
    if groups < 1 or [(r["window"], r["protocol"], r["model"], r["seed"]) for r in rows] != expected:
        raise ValueError("Missing, repeated or reordered measurement")
    lengths, shared = {}, {}
    for r in rows:
        i, p, n = r["window"], r["protocol"], r["length"]
        pair = r["same_reference"], r["common"]
        if (not 1 <= n <= 7 or lengths.setdefault((i, p), n) != n
                or shared.setdefault(i, pair) != pair or pair[0] not in (0, 1)
                or not 0 <= pair[1] <= n or (pair[1] == n) != bool(pair[0])):
            raise ValueError("Invalid reference agreement or horizon")
        check_alternatives(r)
        if (any(not 0 <= r[k] <= n for k in ("base", "chain"))
                or (r["chain"] > 0) != (r["first_rank"] == 1)):
            raise ValueError("Invalid chain or base measurement")
    return lengths, shared


def scores(r):
    return [int(0 < r["first_rank"] <= k) for k in FIRST_K]+[r[m] for m in METRICS[len(FIRST_K):]]


def summarize(rows, *, groups=COUNT, trials=REGISTER["resamples"]):
    lengths, shared = checked(rows, groups)
    # One row per conversation. Reuse the same resampled conversations
    # across both reference protocols, all models and all matched seeds.
    rng = np.random.default_rng(REGISTER["seed"])
    ids = rng.integers(0, groups, (trials, groups))
    counts = np.zeros((trials, groups), dtype=float)
    np.add.at(counts, (np.arange(trials)[:, None], ids), 1)
    by_id = {(r["window"], r["protocol"], r["model"], r["seed"]): scores(r) for r in rows}
    per_seed, effects, refs = [], [], []
    for p in PROTOCOLS:
        total = sum(lengths[i, p] for i in shared)
        refs.append(dict(protocol=p, groups=groups, positions=total,
                         identical=sum(x for x, _ in shared.values()),
                         same_first=sum(n > 0 for _, n in shared.values()),
                         shared_prefix=sum(n for _, n in shared.values())))
        arrays = {}
        for m in RECIPES:
            a = np.array([[by_id[i, p, m, s] for s in SEEDS] for i in shared])
            arrays[m] = a
            for j, seed in enumerate(SEEDS):
                per_seed.append(dict(protocol=p, model=m, seed=seed, groups=groups, positions=total,
                                     **dict(zip(METRICS, a[:, j].sum(axis=0), strict=True))))
        for ref in ("compact-dense", "compact-adapter", "compact"):
            model = "compact-read"
            a, b = arrays[model], arrays[ref]
            paired = (a-b).mean(axis=1)
            limits = np.quantile(counts @ paired/groups, [.025, .975], axis=0)
            for k, metric in enumerate(METRICS):
                delta = paired[:, k]
                effects.append(dict(primary=int((p, model, ref, metric) == PRIMARY), protocol=p,
                                    model=model, reference=ref, metric=metric, groups=groups,
                                    seeds=len(SEEDS), mean=a[:, :, k].mean(),
                                    reference_mean=b[:, :, k].mean(), difference=delta.mean(),
                                    low=limits[0, k], high=limits[1, k],
                                    improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                                    draws=trials))
    return dict(seeds=per_seed, effects=effects, references=refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("panel", "replay", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    data = verified(args.panel, args.replay)
    report = summarize(data)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, records in dict(windows=data, **report).items():
        (args.out/(key+".csv")).write_text(export(records))
