"""Project verifier and drafter work when up to 64 rows serve 1, 2 or 4 requests."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .admission import SOURCES
from .admission_order import orders as panel_orders
from .paired import export

SLOTS = (1, 2, 4)


def project(values, order, slots):
    """List scheduling at time zero. Refill in input order after each completion."""
    if type(slots) is not int or slots not in SLOTS or not values or any(
            type(t) is not int or t <= 0 for t in values):
        raise ValueError("Require an observed path for every request")
    a = np.asarray(order)
    if (a.ndim != 2 or not len(a) or a.shape[1] != len(values) or a.dtype.kind not in "iu"
            or np.any(np.sort(a, axis=1) != np.arange(len(values)))):
        raise ValueError("Use permutations of the complete panel")
    assignments = np.zeros((slots, len(a)), dtype=np.int64)
    rows = np.arange(len(a))
    for durations in np.array(values)[a].T:
        owners = assignments.argmin(axis=0)
        assignments[owners, rows] += durations
    calls = assignments.max(axis=0)
    if (assignments.sum(axis=0) != sum(values)).any() or (calls*slots < sum(values)).any():
        raise ValueError("Work conservation failed")
    return calls


def analyze(panel, rows):
    n = len(rows)
    if (panel not in SOURCES or n != SOURCES[panel][1]
            or [r["case"] for r in rows] != list(range(1, n+1))):
        raise ValueError("Require ordered development records")
    orders = panel_orders(n)
    both = np.array([np.arange(n), np.arange(n-1, -1, -1)])
    for depth in (15, 23, 31):
        previous = None
        for slots in SLOTS:
            width = 64//slots-1
            work = [r[f"d{depth}-w{width}"] for r in rows]
            if any(c > r["tokens"]-1 for c, r in zip(work, rows, strict=True)):
                raise ValueError("More checks than possible after prefill")
            normal, reverse = project(work, both, slots)
            projection = project(work, orders, slots)
            lo, hi = np.quantile(projection, [.025, .975])
            stats = dict(mean_saving_pct="", low_pct="", high_pct="", improved="", ties="", worse="")
            if previous is not None:
                savings = 100*(1-projection/previous)
                q1, q2 = np.quantile(savings, [.025, .975])
                stats.update(mean_saving_pct=savings.mean(), low_pct=q1, high_pct=q2,
                             improved=int((savings > 0).sum()), ties=int((savings == 0).sum()),
                             worse=int((savings < 0).sum()))
            previous = projection
            yield dict(panel=panel, depth=depth, slots=slots, candidates=width,
                       calls=normal, reversed_calls=reverse, drafts=sum(work),
                       verifier_rows=sum(work)*(width+1), orders=len(orders),
                       mean_calls=projection.mean(), low=lo, high=hi, **stats)


def compare(folder):
    for panel, (name, _, signature) in SOURCES.items():
        if sha_file(folder/name) != signature:
            raise ValueError("Changed CPU paths")
        with (folder/name).open() as stream:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        yield from analyze(panel, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    print(export(list(compare(parser.parse_args().measurements))), end="")
