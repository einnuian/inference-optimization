"""Count verification calls under two-slot schedules with each recorded path fixed."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ..candidate_retention import sha_file
from .paired import export

SOURCES = {
    "arithmetic": ("math-depth-routes-14392481.csv", 8,
                   "724ae1f7f2225af10859d02c0db66b87260c6c584817e9b64b0f33ffdd85667a"),
    "mixed": ("mixed-depth-routes-14392482-14392483.csv", 30,
              "079da9df9931b14e9e2226d020714934d1daf505a132dbf7f217759916181f33"),
}


def schedule(work, refill):
    """Arrival time is zero. Admit by input order. Ties use the first free slot."""
    if not work or type(refill) is not bool or any(type(x) is not int or x < 1 for x in work):
        raise ValueError("Expected a nonempty list of positive verification counts")
    free = [0, 0]
    assignments = []
    for i, calls in enumerate(work):
        if refill:
            slot = int(free[0] > free[1])
            start = free[slot]
        else:
            slot = i % 2
            start = max(free) if slot == 0 else assignments[-1][1]
        free[slot] = start+calls
        assignments.append((slot, start, free[slot]))
    return assignments


def packed_bound(work):
    """Exact minimum makespan when the scheduler knows the complete paths."""
    # Partition requests into two sets, keeping each request on one slot.
    reachable = 1
    for calls in work:
        reachable |= reachable << calls
    total = sum(work)
    left = (reachable & ((1 << (total//2+1))-1)).bit_length()-1
    return total-left


def project(panel, depth, rows):
    if panel not in SOURCES or depth not in (15, 23, 31) or len(rows) != SOURCES[panel][1]:
        raise ValueError("Unknown cohort size or depth")
    if [r["case"] for r in rows] != list(range(1, 1+len(rows))):
        raise ValueError("Missing or reordered examples")

    def calls(row, width):
        count = row[f"d{depth}-w{width}"]
        if type(count) is not int or not 1 <= count <= row["tokens"]-1:
            raise ValueError("Invalid number of checks after prefill")
        return count

    # Give an oracle each of the two asymmetric shapes as well as the equal
    # split. Each side keeps its assigned width through its final round.
    split = sum(min(max(calls(a, w), calls(b, 62-w)) for w in (15, 31, 47))
                for a, b in zip(rows[::2], rows[1::2], strict=True))
    work = [calls(row, 31) for row in rows]

    def length(values, refill=True):
        return max(z for _, _, z in schedule(values, refill))

    paired = length(work, False)
    online = length(work)
    # Sorting makes adjacent pairs minimize the sum of their maxima.
    paired_bound = length(sorted(work), False)
    optimum = packed_bound(work)
    if not optimum <= online <= paired or not optimum <= paired_bound <= paired or split > paired:
        raise ValueError("Inconsistent schedule bounds")
    return dict(panel=panel, depth=depth, requests=len(rows), checks=sum(work),
                fixed_pairs=paired, best_fixed_pairs=paired_bound,
                best_fixed_split=split, refill=online, reverse=length(work[::-1]),
                best_packing=optimum, dual_calls=sum(work)-online,
                solo_calls=2*online-sum(work), fewer_pct=100*(1-online/paired))


def compare(root):
    for panel, (name, _, checksum) in SOURCES.items():
        if sha_file(root/name) != checksum:
            raise ValueError("Use the published development paths")
        with (root/name).open() as f:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
        for depth in (15, 23, 31):
            yield project(panel, depth, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    print(export(list(compare(parser.parse_args().measurements))), end="")
