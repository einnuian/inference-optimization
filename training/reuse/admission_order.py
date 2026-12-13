"""Measure how the call projection changes with order, holding every path fixed."""
from __future__ import annotations

import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .admission import SOURCES, project
from .paired import export

SEED = 20261213
TRIALS = 100000


def orders(n):
    if n == 8:
        return np.array(list(permutations(range(n))), dtype=np.int32)
    if n != 30:
        raise ValueError("Use the registered eight or thirty prompts")
    rows = np.broadcast_to(np.arange(n, dtype=np.int32), (TRIALS, n))
    return np.random.default_rng(SEED).permuted(rows, axis=1)


def expected_pairs(work):
    """A request pairs uniformly with any of the n-1 others in a random order."""
    if not work or len(work) % 2 or any(type(x) is not int or x < 1 for x in work):
        raise ValueError("Expected complete pairs with positive counts")
    return sum(max(a, b) for j, a in enumerate(work) for b in work[:j])/(len(work)-1)


def counts(work, index):
    """Maintain the absolute difference between the two slot availability times."""
    expected = expected_pairs(work)
    n = len(work)
    if (index.ndim != 2 or not len(index) or index.shape[1] != n
            or index.dtype.kind not in "iu" or (np.sort(index) != np.arange(n)).any()):
        raise ValueError("Every order must include each request once")
    a = np.asarray(work, dtype=np.int64)[index]
    pairs = np.maximum(a[:, ::2], a[:, 1::2]).sum(axis=1)
    gap = np.zeros(len(index), dtype=np.int64)
    for x in a.T:
        gap = np.abs(gap-x)
    refill = (gap+sum(work))//2
    if np.any(refill > pairs):
        raise ValueError("Immediate admission cannot delay a fixed path")
    return expected, pairs, refill


def compare(root):
    for panel, (name, n, checksum) in SOURCES.items():
        if sha_file(root/name) != checksum:
            raise ValueError("Use the recorded paths for each registered depth")
        index = orders(n)
        with (root/name).open() as stream:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        for depth in (15, 23, 31):
            saved = project(panel, depth, rows)
            work = [r[f"d{depth}-w31"] for r in rows]
            expected, pairs, refill = counts(work, index)
            savings = 100*(1-refill/pairs)
            lo, mid, hi = np.quantile(savings, [.025, .5, .975])
            yield dict(panel=panel, depth=depth, orders=len(index), seed="" if n == 8 else SEED,
                       expected_pairs=expected, mean_pairs=pairs.mean(), mean_refill=refill.mean(),
                       mean_saved=(pairs-refill).mean(), mean_pct=savings.mean(), low_pct=lo,
                       median_pct=mid, high_pct=hi, ties=int((pairs == refill).sum()),
                       input_pct=saved["fewer_pct"],
                       at_least_input=int((refill*saved["fixed_pairs"] <= pairs*saved["refill"]).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    print(export(list(compare(parser.parse_args().measurements))), end="")
