"""Audit the 30-prompt replay and summarize pairwise changes in Qwen calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .discount import RULES
from .leaf_prediction import POLICIES
from .paired import export

DESIGNS = (("dspine", 15), ("dspark", 7), ("dspark", 11), ("dspark", 15))
SOURCE = "9f87d383946f9f6e12b50a207ee4cc84b22707c5ded889beb5d562423cda57fc"
LIMITS = "52c46d66885de86fff0bd1b23c43589a936a2e48cf1dd447f460fc4efb800bde"


def paired(a, b, weights):
    """Positive percentages mean b uses fewer calls. Preserve all paired cases."""
    a, b = np.asarray(a), np.asarray(b)
    if (weights.ndim != 2 or a.shape != b.shape or a.shape != (weights.shape[1],)
            or np.any(a < 0) or np.any(b < 0) or not np.isfinite(a+b).all()
            or np.any(weights < 0) or np.any(weights.sum(axis=1) != len(a))):
        raise ValueError("Invalid paired counts")
    total = np.einsum("ij,j->i", weights, a, optimize=False)
    if not (total > 0).all() or a.sum() == 0:
        raise ValueError("Undefined comparison with zero calls")
    change = np.einsum("ij,j->i", weights, a-b, optimize=False)
    estimates = 100*change/total
    if not np.isfinite(estimates).all():
        raise ArithmeticError("Nonfinite paired estimate")
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(saved_pct=100*(a-b).sum()/a.sum(), low=lo, high=hi,
                wins=int((b < a).sum()), ties=int((a == b).sum()), losses=int((b > a).sum()))


def resample(groups, count=10000, seed=20261213):
    """Draw whole prompts within each source and reuse draws across policies."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or not len(groups) or count < 100:
        raise ValueError("Require at least one stratum and 100 samples")
    rng = np.random.default_rng(seed)
    w = np.zeros((count, len(groups)), dtype=np.int64)
    for g in np.unique(groups):
        mask = groups == g
        n = int(mask.sum())
        w[:, mask] = rng.multinomial(n, [1/n]*n, count)
    return w


def inventory(records, starts):
    data = defaultdict(dict)
    for x in records:
        m, d, k = x["model"], int(x["depth"]), int(x["prompt"])
        r, p = x["ranking"], x["policy"]
        if ((m, d) not in DESIGNS or r not in RULES or p not in POLICIES or not 1 <= k <= 30
                or int(x["source"]) != (k-1)%10 or int(x["training"]) != 27):
            raise ValueError("Unregistered method or source")
        match = starts[m, d, k]
        if (x["baseline"] != match[r] or x["starts"] != match["starts"]
                or not math.isfinite(float(x["mse"])) or float(x["mse"]) < 0):
            raise ValueError("Different starting tree, trajectory or error unit")
        row = {name: int(x[name]) for name in ("baseline", "oracle", "longest", "calls", "edits", "altered")}
        j = m, d, r, p
        if (k in data[j] or not 0 <= row["altered"] <= row["edits"] <= row["calls"] <= int(x["starts"])
                or not 1 <= row["oracle"] <= min(row["longest"], row["calls"], row["baseline"])
                or (p == "fixed" and (row["calls"] != row["baseline"] or row["edits"]))):
            raise ValueError("Infeasible or repeated observation")
        data[j][k] = row
    if len(data) != len(DESIGNS)*len(RULES)*len(POLICIES) or any(len(v) != 30 for v in data.values()):
        raise ValueError("Incomplete comparison")
    return data


def summarize(data):
    weights = resample(np.arange(30)%10)
    rows = []
    for m, d in DESIGNS:
        for r in RULES:
            def values(policy, field="calls"):
                samples = data[m, d, r, policy]
                return np.array([samples[j][field] for j in range(1, 31)])
            start, length = values("fixed"), values("length")
            for p in POLICIES:
                proposed = values(p)
                if any(not np.array_equal(values(p, f), values("fixed", f)) for f in ("oracle", "longest")):
                    raise ValueError("Changed hindsight opportunities")
                out = dict(model=m, depth=d, ranking=r, policy=p, start=int(start.sum()),
                           calls=int(proposed.sum()), edits=int(values(p, "edits").sum()),
                           altered=int(values(p, "altered").sum()), longest=int(values(p, "longest").sum()),
                           oracle=int(values(p, "oracle").sum()))
                for name, ref in (("start", start), ("length", length)):
                    out.update({name+"_"+k: v for k, v in paired(ref, proposed, weights).items()})
                rows.append(out)
    return rows


def run(observed, baseline):
    if sha_file(observed) != SOURCE or sha_file(baseline) != LIMITS:
        raise ValueError("Unrecognized intervention log or baseline")
    with observed.open() as f, baseline.open() as g:
        starts = {(x["model"], int(x["depth"]), int(x["prompt"])): x for x in csv.DictReader(g)}
        return summarize(inventory(csv.DictReader(f), starts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    print(export(run(folder/"leaf-policies-14455545.csv", folder/"search-limits.csv")), end="")


if __name__ == "__main__":
    main()
