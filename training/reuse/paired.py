"""Aggregate paired validation results. Feature tensors stay on the cluster."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .summarize import checked_lines, read
from .train import DATA_SHA


def validate(rows, models):
    ids, original, extra = set(), set(), set()
    summary = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        length, n, panel, group = r["length"], r["recorded"], r["panel"], r["group"]
        if (not 1 <= length <= n <= 7 or not 0 <= r["agreement"] <= n
                or not 0 <= r["first_prob"] <= 1 or r["id"] in ids
                or set(r["models"]) != set(models)):
            raise ValueError("Inconsistent validation row")
        ids.add(r["id"])
        if panel == "selection":
            original.add(group)
        elif panel == "additional" and group not in extra:
            extra.add(group)
        else:
            raise ValueError("Unexpected panel or repeated additional group")
        for name, s in r["models"].items():
            if (not 0 <= s["hits"] <= length or not 0 <= s["base_hits"] <= length
                    or len(s["forced"]) != n or len(s["kl"]) != n
                    or not np.isfinite(s["kl"]).all() or min(s["kl"]) < -1e-4
                    or not set(s["forced"]) <= {0, 1} or s["first_rank"] < 1
                    or s["same_first"] not in (0, 1)
                    or (s["same_first"] and s["forced"][0] != int(s["hits"] > 0))):
                raise ValueError("Inconsistent draft measurements")
            a = summary[panel+"/"+name]
            for j, v in enumerate([s["hits"] > 0, s["hits"] > 1, length >= 2, 1]):
                a[j] += int(v)
    if original & extra or not original or not models:
        raise ValueError("Empty selection or overlapping groups")
    return dict(summary)


def load(folders):
    """Pair replays by the original receipt, exact order, cut and teacher labels."""
    rows = None
    for folder in map(Path, folders):
        m = read(folder/"complete.json")
        batch = checked_lines(folder/"predictions.jsonl", m["sha256"])
        if (m["teacher"] != TARGET or m["data"] != DATA_SHA
                or validate(batch, m["revisions"]) != m["summary"]):
            raise ValueError("Incompatible checkpoint results")
        if rows is None:
            if m["replay"] is not None:
                raise ValueError("Provide the original diagnostic first")
            receipt = sha_file(folder/"complete.json")
            rows = batch
            continue
        if m["replay"] != receipt or len(rows) != len(batch):
            raise ValueError("Replay uses different teacher features")
        for old, new in zip(rows, batch):
            if ({**old, "models": {}} != {**new, "models": {}}
                    or old["models"].keys() & new["models"].keys()):
                raise ValueError("Changed validation sample or duplicate model")
            old["models"].update(new["models"])
    if not rows:
        raise ValueError("Missing validation file")
    return rows


def metrics(row, name):
    s = row["models"][name]
    values = {"matched_prefix": s["hits"], "base_prefix": s["base_hits"],
              "base_first": int(s["base_hits"] > 0), "first_kl": s["kl"][0],
              "first_disagreement": 1-s["same_first"]}
    # Best possible rank with ties. Actual top-1 uses the recursive draft's choice.
    for k in (2, 4, 8, 16, 64):
        values[f"rank_le_{k}"] = int(s["first_rank"] <= k)
    for j in range(1, 8):
        if row["length"] >= j:
            values[f"prefix_{j}"] = int(s["hits"] >= j)
        if row["recorded"] >= j:
            values[f"forced_{j}"] = s["forced"][j-1]
    return values


def summarize(rows, reference="dspark", trials=4000, seed=20261211):
    """Resample whole groups, keeping every model on exactly the same turns."""
    by_panel = defaultdict(list)
    for r in rows:
        by_panel[r["panel"]].append(r)
    rng = np.random.default_rng(seed)
    records = []
    for panel, part in by_panel.items():
        names = sorted(part[0]["models"])
        if reference not in names or trials < 100:
            raise ValueError("Missing reference or too few resamples")
        groups = {g: i for i, g in enumerate(sorted({r["group"] for r in part}))}
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=trials)
        ref = names.index(reference)
        buckets = defaultdict(list)
        for row in part:
            scores = [metrics(row, name) for name in names]
            for key in scores[0]:
                buckets[key].append((groups[row["group"]], [s[key] for s in scores]))
        for key, cases in buckets.items():
            counts = np.zeros(len(groups))
            totals = np.zeros((len(groups), len(names)))
            for idx, vals in cases:
                totals[idx] += vals
                counts[idx] += 1
            n = len(cases)
            sums = totals.sum(axis=0)
            sampled_n = np.einsum("ig,g->i", weights, counts)
            valid = sampled_n > 0
            means = np.einsum("ig,gj->ij", weights[valid], totals) / sampled_n[valid, None]
            if not np.isfinite(means).all():
                raise ValueError("Non-finite bootstrap estimate")
            delta = means - means[:, ref:ref+1]
            low, high = np.quantile(delta, [.025, .975], axis=0)
            for j, name in enumerate(names):
                records.append(dict(panel=panel, model=name, metric=key, groups=int((counts>0).sum()),
                                    n=n, total=sums[j], mean=sums[j]/n, reference=reference,
                                    difference=(sums[j]-sums[ref])/n, low=low[j], high=high[j],
                                    samples=int(valid.sum())))
    return records


def export(records):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow({k: format(v, ".9g") if isinstance(v, float) else v for k, v in r.items()})
    return f.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--reference", default="dspark")
    args = parser.parse_args()
    print(export(summarize(load(args.folders), args.reference)), end="")


if __name__ == "__main__":
    main()
