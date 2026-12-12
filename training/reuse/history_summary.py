"""Compare eleven-slot DSpark vocabulary replays with ten paired benchmark groups."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .prompt_interval import interval

CAPS = (8192, 32768)
RULES = ("fixed", "verified", "longer", "rejected")


def read_panel(root, names):
    for filename in names:
        with (root/filename).open(newline="") as f:
            yield from csv.DictReader(f)


def index(control, trials):
    """Require exactly the same reference lengths for every source and method."""
    base, seen = {}, {}
    for r in control:
        if (r["depth"], r["proposal"], r["method"]) != ("11", "recursive", "chain"):
            continue
        i = int(r["prompt"])
        n, rounds = int(r["starts"]), int(r["rounds"])
        if i in base or not 1 <= i <= 30 or not 1 <= rounds <= n <= 127:
            raise ValueError("Invalid or duplicate dense chain")
        base[i] = n, rounds
    if set(base) != set(range(1,31)):
        raise ValueError("Expected three cases from each of ten sources")
    for r in trials:
        i, k, rule = int(r["prompt"]), int(r["k"]), r["method"]
        key = (k, rule, i)
        if (key in seen or i not in base or r["depth"] != "11" or k not in CAPS
                or rule not in RULES or int(r["starts"]) != base[i][0]):
            raise ValueError("Changed or duplicate history replay")
        count, total = int(r["rounds"]), int(r["size"])
        if (not 1 <= count <= int(r["starts"]) or not count*k <= total <= count*(k+1280)
                or rule == "fixed" and total != count*k or not 0 <= int(r["available"]) <= count):
            raise ValueError("Unexpected vocabulary size or visit count")
        seen[key] = count
    if len(seen) != 30*len(CAPS)*len(RULES):
        raise ValueError("Missing history comparison")
    return base, seen


def summary(base, counts):
    """Replicate artifacts.panel and transfer.additional's three passes over ten sources."""
    for k in CAPS:
        def series(rule):
            return [counts[k,rule,i] for i in range(1,31)]
        candidate = series("rejected")
        for name in (*RULES[:-1], "full"):
            ref = series(name) if name != "full" else [base[i][1] for i in range(1,31)]
            pairs = [(sum(ref[i::10]), sum(candidate[i::10])) for i in range(10)]
            result = interval(pairs)
            yield dict(k=k, baseline=name, rounds=sum(ref), rejected=sum(candidate),
                       first_ten=sum(ref[:10])-sum(candidate[:10]),
                       other_twenty=sum(ref[10:])-sum(candidate[10:]),
                       wins=sum(a>b for a,b in zip(ref, candidate)),
                       ties=sum(a==b for a,b in zip(ref, candidate)),
                       losses=sum(a<b for a,b in zip(ref, candidate)),
                       improved_groups=result["faster"], tied_groups=sum(a==b for a,b in pairs),
                       **{key: round(x,6) for key, x in result.items() if key.endswith("_pct")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    path = parser.parse_args().folder
    base, counts = index(read_panel(path, ["depth-14373438.csv", "depth-14373439.csv"]),
                         read_panel(path, ["offpath-14373990.csv", "offpath-14373991.csv"]))
    records = list(summary(base, counts))
    import sys
    w = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)


if __name__ == "__main__":
    main()
