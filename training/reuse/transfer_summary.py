"""Pair complete answer trajectories and export their de-identified call counts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from . import discount
from .artifacts import digest, read
from .compact_probe import CHECKPOINT
from .paired import export
from .summarize import checked_lines
from .task_cost import resamples
from .train import DATA_SHA
from .transfer_probe import (CAP, DEPTH, EXPECTED, MATH_CAP, MATH_INPUTS, MATH_RECORDS,
                             SIZE, check_paths, limits)
from .validation_sample import EXPECTED_INPUTS, EXPECTED_ROWS

# Job 14391272 and the common answers of 14389735, 14389736 and 14390587.
# Each row contributes its prompt and answer digests, token count and stop flag.
IDENTITY = {
    8: "d996e3472c8b53f83a62daace2b24ad2fd4524522aa0ec7aa780a2c9fcd31c7e",
    64: "c3bb1cbbaa900c52ad5e72636046011c50964b7ce945ae7056ef9af70b5cd3ab",
}
WEIGHTS = {"dspark": "03326e5043815da1f81b109078b2889737c26017",
           "dspine": "3b1e69d0354f9281fd6d9e3ca0cbf39c8185db63", "compact": CHECKPOINT}

# Hash every advance, including the final partial step, in conversation order.
CONTROLS = {
    ("dspark", "original"): "260740bffe7ac0a73a120387ec277300424d160e1a4cbac6dd38f931fdc64200",
    ("dspine", "original"): "9e8db428b99b8d1b6cf57787865e56eece0b5f2cab5dd73face1786f135525b9",
    ("compact", "original"): "9878ad5c96b26244fd234f9d277f76f351fa6c6519953bdfa5fca4d66698d1bd",
    ("compact", "suffix"): "cb44657d9f37d16d58dfc4ba1c8a35cfd94f47c004819786dbb3ab1dd1ccea92",
    ("compact", "branch"): "bf21ce6ebecc718401087795fb775d4daeb13f0c0ee8df2a61e77fc602619658",
}


def part(folder, label):
    info = read(folder/"inputs.json")
    receipt = read(folder/"complete.json")
    math = label == "math"
    cap = MATH_CAP if math else CAP
    expected = list(range(8)) if math else list(range(int(label == "odd"), SIZE, 2))
    if (receipt["inputs"] != sha_file(folder/"inputs.json") or info["part"] != label
            or info["indices"] != expected or info["cap"] != cap or info["threads"] != 16
            or info["data"] != DATA_SHA or info["teacher"] != TARGET or info["weights"] != WEIGHTS):
        raise ValueError("Changed transfer configuration")
    if math:
        if info["evidence"] != {"inputs": MATH_INPUTS, "answers": MATH_RECORDS}:
            raise ValueError("Unregistered math replay")
    elif info["inputs"] != EXPECTED_INPUTS or info["evidence"]["sample"] != EXPECTED_ROWS:
        raise ValueError("Changed conversation sample")
    if "ranking" in info and info["ranking"] != list(discount.RULES):
        raise ValueError("Unexpected path ranking rules")
    rows = checked_lines(folder/"progress.jsonl", receipt["sha256"])
    for row, i in zip(rows, expected, strict=True):
        check_paths(row, i, cap, ranking="ranking" in info)
    if (digest([r["answer"] for r in rows]) != EXPECTED[label] or
            receipt["answers"] != EXPECTED[label] or receipt["same_answers"] is not True):
        raise ValueError("Changed reference answers")
    return rows, {k: v for k, v in info.items() if k not in ("part", "indices")}


# Jobs 14392260, 14392263 and 14392264 contain the same chain of advances
# for four original trees and the DSpine depth-31 half-score control.
REPLAY = {
    8: "bf415084d303e222b6a81b3d5bad17fe9c906ced64738f57490e5f55ce1d2059",
    64: "f7a6a04eb672f72d2cd2bc9ba9e9f3f12d4dfb0255114df97a590b9c436aa58c",
}
MATH23 = "904cd02284276c3a5c2497afe779b95320bd72fb4763e702fe6745bff3e19976"


def ranking_counts(rows):
    shared = [(m, "original") for m in ("compact", "dspark", "dspine", "dspine-long")]
    shared.append(("dspine-long", "half"))
    if digest([[r["paths"][m][k] for r in rows] for m, k in shared]) != REPLAY[len(rows)]:
        raise ValueError("Ranking experiment changed a reference trajectory")
    if len(rows) == 8 and digest([r["paths"]["dspine-23"]["original"] for r in rows]) != MATH23:
        raise ValueError("Depth 23 differs from job 14392481")
    return count_ranking(rows)


def count_ranking(rows):
    """Count calls after the experiment-specific reference checks pass."""
    return [dict(case=r["index"]+1, output_tokens=r["length"], stopped=int(r["stopped"]),
                 **{model+"-"+rule: len(r["paths"][model][rule]) for model in discount.DEPTHS
                    for rule in ("chain", *discount.RULES)}) for r in rows]


def pair(rows, *, ranking=False):
    n = len(rows)
    signature = [[r[k] for k in ("prompt", "answer", "length", "stopped")] for r in rows]
    if (n not in IDENTITY or [r["index"] for r in rows] != list(range(n))
            or digest(signature) != IDENTITY[n]):
        raise ValueError("Changed input, output, termination or order")
    if ranking:
        return ranking_counts(rows)
    if n == SIZE:
        for (model, rule), expected in CONTROLS.items():
            if digest([r["paths"][model][rule] for r in rows]) != expected:
                raise ValueError(f"Changed previous {model} {rule} trajectories")
    return [dict(case=r["index"]+1, output_tokens=r["length"], stopped=int(r["stopped"]),
                 **{model+"-"+rule: len(r["paths"][model][rule])
                    for model, depth in DEPTH.items() for rule in limits(depth)}) for r in rows]


def load(folders, *, ranking=False):
    if len(folders) == 1:
        rows, a = part(folders[0], "math")
    elif len(folders) == 2:
        even, a = part(folders[0], "even")
        odd, b = part(folders[1], "odd")
        if a != b:
            raise ValueError("Different replay versions or datasets")
        rows = [r for both in zip(even, odd, strict=True) for r in both]
    else:
        raise ValueError("Use one math replay or the even and odd conversation replays")
    if ranking != ("ranking" in a):
        raise ValueError("Select the experiment recorded in the input receipts")
    return pair(rows, ranking=ranking)


def contrasts(rows, *, ranking=False):
    n = len(rows)
    if n == SIZE:
        w = np.random.default_rng(20261213).multinomial(n, [1/n]*n, size=10000)
    elif n == 8:
        w = resamples(n, 1)
    else:
        raise ValueError("Unknown panel")
    comparisons = [(m+"-original", m+"-"+p) for m in ("dspark", "dspine", "compact")
                   for p in ("suffix", "branch", "frontier")]
    comparisons.extend(("dspine-long-d%d-t%d" % (a, t), "dspine-long-d%d-t%d" % (b, t))
                       for t in (1, 2) for a, b in ((15, 23), (15, 31), (23, 31)))
    if ranking:
        comparisons = [(m+"-"+a, m+"-"+b) for m in discount.DEPTHS
                       for i, b in enumerate(("chain", *discount.RULES))
                       for a in ("chain", *discount.RULES)[:i]]
    return changes(rows, comparisons, w)


def changes(rows, comparisons, w):
    """Resample whole trajectories, comparing sums over the same draws."""
    out = []
    for base, arm in comparisons:
        x, y = (np.array([r[m] for r in rows]) for m in (base, arm))
        if np.any(x < 0) or np.any(y < 0) or np.any((x == 0) != (y == 0)) or np.any(w@x <= 0):
            raise ValueError("Inconsistent or empty trajectory")
        lo, hi = np.quantile(100*(1-(w@y)/(w@x)), [.025, .975])
        out.append(dict(reference=base, method=arm, checks=int(x.sum()), new_checks=int(y.sum()),
                        fewer=int((y < x).sum()), more=int((y > x).sum()), ties=int((y == x).sum()),
                        saved_pct=float(100*(1-y.sum()/x.sum())), low=float(lo), high=float(hi)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--contrasts", action="store_true")
    parser.add_argument("--ranking", action="store_true")
    args = parser.parse_args()
    counts = load(args.runs, ranking=args.ranking)
    print(export(contrasts(counts, ranking=args.ranking) if args.contrasts else counts), end="")
