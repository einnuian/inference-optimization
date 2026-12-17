"""Pair the time spent on each task with the number of correct answers it yields."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .math_summary import checked_tables, read_records
from .paired import export
from .serving import plan


def resamples(n, batch, trials=10000, seed=20261212):
    """Keep both repeats together. Each consecutive group of four spans the quartiles."""
    if n not in (4,8,16,24,32) or batch not in (1,4) or trials < 100:
        raise ValueError("Expected the registered development panel and batch size")
    if n == 4:
        # A single batch or one observation per length stratum gives no variation.
        return np.empty((0, n//batch))
    rng = np.random.default_rng(seed)
    width = n//4
    weights = np.empty((trials, n//batch))
    strata = 4//batch
    for j in range(strata):
        weights[:, j::strata] = rng.multinomial(width, np.full(width, 1/width), size=trials)
    return weights


def units(table, n, batch):
    """A timed batch contributes its elapsed time once, including unsuccessful attempts."""
    times, answers = table
    elapsed = np.zeros(n//batch)
    correct = np.zeros((n//batch, 2*batch), dtype=int)
    outputs = []
    for j, group in enumerate(plan(n, 0, batch)):
        for r in range(2):
            elapsed[j] += times[batch, r, min(group)]
            for slot, i in enumerate(group):
                value = answers[batch, r, i]
                correct[j,r*batch+slot] = value[2] == "correct"
                outputs.append(value[0])
    return elapsed, correct, outputs


def contrast(candidate, reference, weights):
    """Positive savings mean the candidate used fewer GPU-seconds per correct answer."""
    x, hits, ids = candidate
    y, base, ref_ids = reference
    if (x.shape != y.shape or hits.shape != base.shape or len(x) != len(hits)
            or len(ids) != hits.size or len(ref_ids) != hits.size):
        raise ValueError("Unpaired questions or repeats")
    good, other = hits.sum(axis=1), base.sum(axis=1)
    a, b = int(good.sum()), int(other.sum())
    change = 100*(a-b)/hits.size
    savings = 100*(1-(x.sum()*b)/(y.sum()*a)) if a and b else ""
    low = high = acc_low = acc_high = ""
    valid = 0
    if len(weights):
        draws = np.einsum("qi,im->qm", weights, np.column_stack([x, y, good, other]))
        t, u, h, r = draws.T
        acc_low, acc_high = np.quantile(100*(h-r)/hits.size, [.025,.975])
        valid = int(((h > 0) & (r > 0)).sum())
        # Never silently discard resamples with no correct answer.
        if valid == len(weights):
            low, high = np.quantile(100*(1-(t*r)/(u*h)), [.025,.975])
    return dict(attempts=hits.size, identical=sum(i == j for i,j in zip(ids, ref_ids)),
                correct=a, reference_correct=b, gained=int((hits > base).sum()),
                lost=int((hits < base).sum()), accuracy_pp=change,
                accuracy_low_pp=acc_low, accuracy_high_pp=acc_high,
                seconds=x.sum(), reference_seconds=y.sum(),
                seconds_per_correct=x.sum()/a if a else "",
                reference_seconds_per_correct=y.sum()/b if b else "",
                saved_per_correct_pct=savings, saved_low_pct=low, saved_high_pct=high,
                resamples=len(weights), defined_cost_resamples=valid)


def comparisons(identity, records, trials=10000):
    n = identity["n"]
    tables = checked_tables(identity, records)
    rows = []
    for batch in (1,4):
        weights = resamples(n, batch, trials)
        paired = {m: units(tables[m], n, batch) for m in sorted(tables)
                  if batch == 1 or m.startswith("vllm/")}
        # Include both native engines, both full chains and both sides of each ablation.
        # Keep all pairings so a reader can compare any two measured methods.
        for method, sample in paired.items():
            for ref, other in paired.items():
                if method == ref:
                    continue
                rows.append(dict(job=identity["slurm"], gpu=identity["gpu"], method=method,
                                 reference=ref, batch=batch, questions=n,
                                 **contrast(sample, other, weights)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(export(comparisons(*read_records(parser.parse_args().folder))), end="")
