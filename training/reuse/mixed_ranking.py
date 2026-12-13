"""Keep a failed replication visible and measure its influence on the ranking study.

Only the four published run receipts enter this analysis. The original
transfer_summary.pair(..., ranking=True) continues to reject the mismatch.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .artifacts import digest
from .paired import export
from .transfer_summary import REPLAY, SIZE, changes, contrasts, count_ranking, pair, part

# Lookup: 14392263, 14392264. Ranking: 14393324, 14393325. Even half first.
RECEIPTS = (
    "29fff00a096c8d18cc64b2342dc0fcdce6a7855f5c41c138025b2ccf8d721fc2",
    "5d74b8e6ed9ef34d970e36d1c73d87e96a105ba5a7efc1d53e869d532be8b9eb",
    "561174aecf2a453e94c38e732a55fb7dd8ef71ee03a4005cb34bd8948eac8905",
    "128889999126231d32d297bfd17e33a5ca6f17bfde1340dbfdb7ce7333f34ead",
)
SHARED = (("compact", "original", "original"), ("dspark", "original", "original"),
          ("dspine", "original", "original"), ("dspine-long", "d31-t1", "original"),
          ("dspine-long", "d31-t2", "half"))
IDENTITY_FIELDS = ("index", "prompt", "answer", "length", "stopped")


def deviations(first, second):
    """Compare every advance of every shared control, even when counts tie."""
    if len(first) != SIZE:
        raise ValueError("Expected the full conversation panel")
    for i, (x, y) in enumerate(zip(first, second, strict=True)):
        if x["index"] != i or any(x[k] != y[k] for k in IDENTITY_FIELDS):
            raise ValueError("Changed input, output, order or stop condition")
    out = []
    for model, old, new in SHARED:
        for x, y in zip(first, second, strict=True):
            a, b = x["paths"][model][old], y["paths"][model][new]
            if a != b:
                if sum(a) != sum(b) or any(type(c) is not int or c <= 0 for c in a+b):
                    raise ValueError("Incomplete trajectory")
                j = next(j for j, (p, q) in enumerate(zip(a, b)) if p != q)
                out.append(dict(case=x["index"]+1, model=model, rule=new, first_call=j+1,
                                offset=sum(a[:j]), earlier=a[j], later=b[j],
                                earlier_calls=len(a), later_calls=len(b)))
    return out


def verify(first, second):
    pair(first)
    if digest([[r["paths"][m][k] for r in first] for m, k, _ in SHARED]) != REPLAY[SIZE]:
        raise ValueError("Lookup study changed the published reference")
    diff = deviations(first, second)
    expected = dict(case=21, model="dspark", rule="original", first_call=25,
                    offset=89, earlier=4, later=3, earlier_calls=34, later_calls=35)
    if diff != [expected]:
        raise ValueError("Reference differences changed")
    a, b = (r[20]["paths"]["dspark"]["original"] for r in (first, second))
    if b != a[:24]+[3, 1]+a[25:]:
        raise ValueError("An additional advance changed after the divergence")
    return count_ranking(second)


def load(folders):
    if tuple(sha_file(f/"complete.json") for f in folders) != RECEIPTS:
        raise ValueError("Use the published lookup and ranking receipts in order")
    groups = []
    for offset, ranking in ((0, False), (2, True)):
        a, x = part(folders[offset], "even")
        b, y = part(folders[offset+1], "odd")
        if x != y or ("ranking" in x) != ranking:
            raise ValueError("Changed replay settings")
        groups.append([r for rows in zip(a, b, strict=True) for r in rows])
    verify(*groups)
    return tuple(groups)


def sensitivity(rows):
    if [r["case"] for r in rows] != list(range(1, SIZE+1)):
        raise ValueError("Expected all 64 cases in their original order")
    all_rows = contrasts(rows, ranking=True)
    remaining = [r for r in rows if r["case"] != 21]
    n = len(remaining)
    draws = np.random.default_rng(20261213).multinomial(n, [1/n]*n, size=10000)
    subset = changes(remaining, [(r["reference"], r["method"]) for r in all_rows], draws)
    return [dict(cases=k, **r) for k, group in ((SIZE, all_rows), (n, subset)) for r in group]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs=4)
    parser.add_argument("--view", choices=("counts", "changes", "differences"), default="counts")
    args = parser.parse_args()
    old, new = load(args.runs)
    rows = count_ranking(new)
    if args.view == "changes":
        rows = sensitivity(rows)
    if args.view == "differences":
        rows = deviations(old, new)
    print(export(rows), end="")
