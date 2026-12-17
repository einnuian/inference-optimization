"""Estimate the change at trained and unselected locations in each answer."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest
from .diagnostic import WIDTH
from .exposure import BEFORE, NAMES, choose
from .paired import export, validate
from .summarize import checked_lines, read
from .supervision import selection
from .train import BATCH, DATA_SHA, STEPS, check_data

SIDES = ("trained", "other")


def verify_pairs(data, rows, planned):
    """Reconstruct membership with the training sampler and original group IDs."""
    if not data or len(data) != len(planned):
        raise ValueError("Incomplete pairs")
    groups = set()
    for j, (record, (cursor, index, a, b)) in enumerate(zip(data, planned), 1):
        row = rows[index]
        group = digest(row["group_id"])
        size = len(row["completion_ids"])
        if (record["pair"] != j or record["update"] != 1+cursor//BATCH
                or not BEFORE < record["update"] <= STEPS
                or record["tokens"] != size or group in groups or record["group"] != group
                or min(a, b) < 0 or max(a, b)+WIDTH > size or abs(a-b) < WIDTH):
            raise ValueError("Changed history or duplicate conversation")
        groups.add(group)
        for side, cut in zip(SIDES, (a, b)):
            r = record[side]
            if r["cut"] != cut:
                raise ValueError("Unexpected window")
            validate([dict(r, recorded=WIDTH, first_prob=r["confidence"], panel="selection",
                           id=j, group=group)], NAMES)


def load(root, folder, replays):
    m = read(folder/"study.json")
    data = checked_lines(folder/"pairs.jsonl", m["sha256"])
    if (m["teacher"] != TARGET or m["data"] != DATA_SHA or m["n"] != m["eligible"]
            or m["n"] != len(data) or set(m["files"]) != set(NAMES)):
        raise ValueError("Incomplete or unexpected study")
    if len(replays) != len(NAMES):
        raise ValueError("One validation replay per training snapshot is required")
    for name, path in zip(NAMES, replays):
        replay = read(path/"complete.json")
        if (replay["teacher"] != TARGET or replay["data"] != DATA_SHA or
                replay["revisions"][name] != m["files"][name]):
            raise ValueError("Training snapshot differs from validation replay")
    base = root/"data/local-round1"
    with closing(RegeneratedRows(base/"train.jsonl", split="train", revision=TARGET)) as rows, \
            closing(RegeneratedRows(base/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as valid:
        check_data(base, rows, valid)
        plan, _ = choose(rows, selection(rows, BATCH*STEPS))
        if m["sample"] != digest(plan):
            raise ValueError("Sampling plan has changed")
        verify_pairs(data, rows, plan)
    return data


def outcomes(r, model):
    s = r["models"][model]
    return dict(matched_prefix=s["hits"], first=int(s["hits"] >= 1),
                first_kl=s["kl"][0], mean_kl=sum(s["kl"])/WIDTH,
                forced_hits=sum(s["forced"]), base_prefix=s["base_hits"],
                **{f"prefix_{k}": int(s["hits"] >= k) if r["length"] >= k else np.nan
                   for k in (2, 3, 7)})


def summarize(rows, trials=4000, seed=20261212):
    """Resample entire conversations, including both positions and both models."""
    if len(rows) < 2 or trials < 100:
        raise ValueError("Insufficient observations or resamples")
    raw = [[outcomes(row[s], m) for s in SIDES for m in NAMES] for row in rows]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(rows), np.full(len(rows), 1/len(rows)), size=trials)
    result = []
    for key in raw[0][0]:
        v = np.asarray([[x[key] for x in group] for group in raw])
        # Compare complete pairs even for late positions censored by EOS.
        mask = np.isfinite(v).all(axis=1)
        if not mask.any():
            continue
        a, b, c, d = v[mask].mean(axis=0)
        delta = v[mask, 1]-v[mask, 0]-v[mask, 3]+v[mask, 2]
        w = weights[:, mask]
        n = w.sum(axis=1)
        valid = n > 0
        diff = np.einsum("ij,j->i", w[valid], delta)/n[valid]
        low, high = np.quantile(diff, [.025, .975])
        result.append(dict(metric=key, pairs=int(mask.sum()), trained_before=a, trained_after=b,
                           other_before=c, other_after=d, trained_change=b-a, other_change=d-c,
                           interaction=delta.mean(), low=low, high=high, samples=int(valid.sum())))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("replays", nargs=2, type=Path)
    args = p.parse_args()
    print(export(summarize(load(args.root, args.folder, args.replays))), end="")


if __name__ == "__main__":
    main()
