"""Enumerate paired prompt resamples for the small, ten-benchmark timing panel."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import combinations_with_replacement
from math import factorial, isfinite, prod
from pathlib import Path
import sys


def distribution(pairs):
    """Give every ordered draw its exact multiplicity without drawing random seeds."""
    n = len(pairs)
    if not 2 <= n <= 10 or any(not (isfinite(t) and t > 0) for row in pairs for t in row):
        raise ValueError("Expected positive paired times for two to ten prompts")
    result = []
    f = factorial(n)
    for indices in combinations_with_replacement(range(n), n):
        ways = f // prod(factorial(x) for x in Counter(indices).values())
        a, b = map(sum, zip(*(pairs[i] for i in indices)))
        result.append((100*(1-b/a), ways))
    if sum(w for _, w in result) != n**n:
        raise ValueError("Lost prompt multiplicity")
    return sorted(result)


def interval(pairs):
    """Percentile endpoints are the first values reaching 2.5% and 97.5% of the mass."""
    ordered = distribution(pairs)
    draws = len(pairs)**len(pairs)
    def quantile(numerator):
        cumulative = 0
        for value, weight in ordered:
            cumulative += weight
            if 40*cumulative >= numerator*draws:
                return value
        raise ArithmeticError("Missing percentile")
    x, y = map(sum, zip(*pairs))
    omitted = [100*(1-(y-b)/(x-a)) for a, b in pairs]
    return dict(prompts=len(pairs), faster=sum(b < a for a, b in pairs), saved_pct=100*(1-y/x),
                low_pct=quantile(1), high_pct=quantile(39),
                omit_low_pct=min(omitted), omit_high_pct=max(omitted))


def paired(rows, reference, candidate):
    """Treat repeats as measurements of a single prompt and hold token counts fixed."""
    if reference == candidate:
        raise ValueError("Two distinct methods required")
    batch, jobs = {}, set()
    for row in rows:
        name = row["method"]
        if name not in (reference, candidate):
            continue
        key = int(row["prompt"]), int(row["repeat"])
        group = batch.setdefault(key, {})
        jobs.add(row["job"])
        seconds, tokens = float(row["seconds"]), int(row["output_tokens"])
        if (name in group or row["serial_same"] != "1" or seconds <= 0
                or not isfinite(seconds) or tokens <= 0):
            raise ValueError("Duplicate, invalid or unequal output")
        group[name] = seconds, tokens
    prompts = sorted({i for i, _ in batch})
    if len(jobs) != 1 or set(batch) != {(i,j) for i in prompts for j in (0,1)}:
        raise ValueError("Expected exactly two repeats from one allocation")
    pairs = []
    for i in prompts:
        seen = [batch[i,j] for j in (0,1)]
        if any(len(r) != 2 or r[reference][1] != r[candidate][1] for r in seen):
            raise ValueError("Missing method or mismatched lengths")
        pairs.append(tuple(sum(r[key][0] for r in seen) for key in (reference, candidate)))
    return dict(job=jobs.pop(), reference=reference, candidate=candidate, **interval(pairs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    writer = None
    for job, ref, trial in [
        ("14370945", "dspark/fresh", "dspark/supported"),
        ("14372201", "dspark/graph-7", "dspark/graph-11"),
        ("14372201", "dspark/graph-11", "dspark/graph-15"),
        ("14372201", "dspine/graph-15", "dspark/graph-11"),
    ]:
        with (args.directory/f"a6000-{job}.csv").open() as stream:
            record = paired(csv.DictReader(stream), ref, trial)
        if record["job"] != job or record["prompts"] != 10:
            raise ValueError("Changed panel or allocation")
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(record), lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)


if __name__ == "__main__":
    main()
