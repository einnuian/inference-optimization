"""Replay chain and tree policies on the same recorded continuations."""
from __future__ import annotations

import argparse
import csv
import heapq
from pathlib import Path
import sys

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, read
from .extension import visits
from .fork import pack, progress_on_reference
from .grid import PASS_SHA
from .peers import catalog
from .trajectory import TRACE_SHA
from .wide import prefix_maps


def best_first(logp, rows):
    """CPU reference searching all candidate branches ordered by prefix log mass."""
    heap = [(0., ())]
    kept = []
    while len(kept) < rows:
        loss, path = heapq.heappop(heap)
        if path:
            kept.append(path)
            if len(kept) == rows:
                break
        t = len(path)
        if t < len(logp):
            prev = path[-1] if path else 0
            for lane, value in enumerate(logp[t][prev]):
                heapq.heappush(heap, (loss-value, path+(lane,)))
    return kept


def heap_steps(scores, target, n, temperature):
    logp = (scores.float()/temperature).log_softmax(-1)
    result = []
    if len(logp) != len(target):
        raise ValueError("Missing target lanes")
    for i, (data, truth) in enumerate(zip(logp.tolist(), target.tolist())):
        paths = best_first(data, n)
        matches = sum(tuple(truth[:len(p)]) == p for p in paths)
        result.append(min(matches+1, len(target)-i))
    return result


def evaluate(table, sweep=False):
    scores, target, original = table["scores"], table["target"], table["chain"]
    n = len(original)
    if (scores.shape != (n, 15, 16, 16) or not torch.isfinite(scores).all()
            or target.shape != (n, 15) or target.min() < -1 or target.max() > 15):
        raise ValueError("Corrupt table")
    remaining = torch.arange(n, 0, -1)
    def chain(hits):
        return torch.minimum(hits.int().cumprod(1).sum(1)+1, remaining).tolist()
    top = prefix_maps(scores.argmax(-1)).squeeze(-1)
    if chain(top == target) != original:
        raise ValueError("The recorded trajectory cannot be reproduced")
    arms = {"chain": original, "oracle-lanes": chain(target >= 0)}
    # The primary policy is one runner-up, a 15-row verifier and unit temperature.
    for c in ([.25, .5, 1., 2.] if sweep else [1.]):
        for k in ((1, 2, 3) if sweep else (1,)):
            for keep in ((0, 7, 11) if sweep and k == 1 else (0,)):
                name = f"fork{k}-t{c:g}-keep{keep}"
                tree = pack(scores, 15, alternatives=k, temperature=c, keep=keep)
                arms[name] = progress_on_reference(tree, target, remaining).tolist()
        arms[f"heap-t{c:g}"] = heap_steps(scores, target, 15, c)
    return {k: len(visits(v)) for k, v in arms.items()}


def tables(folder, sweep=False):
    m = read(folder/"study.json")
    exploratory = m["reference"] == TRACE_SHA
    if (m["reference"] not in (TRACE_SHA, PASS_SHA) or m["panel"] != PANEL_SHA
            or m["dspine"] != catalog()["models"]["dspine"]["revision"] or m["target"] != TARGET
            or len(m["records"]) != (10 if exploratory else 20)
            or len(set(r["prompt"] for r in m["records"])) != len(m["records"])):
        raise ValueError("Study provenance changed")
    if not exploratory and sweep:
        raise ValueError("Use the exploratory prompts for parameter sweeps")
    for i, r in enumerate(m["records"]):
        path = folder/f"grid-{i:02}.pt"
        if path.name != r["file"] or sha_file(path) != r["sha256"]:
            raise ValueError("Changed table")
        data = torch.load(path, weights_only=True, map_location="cpu")
        if len(visits(data["chain"])) != r["rounds"] or len(data["chain"]) != r["anchors"]:
            raise ValueError("Different reference")
        yield r, data


def export(folder, sweep=False):
    for r, data in tables(folder, sweep):
        yield dict(prompt=r["prompt"], anchors=r["anchors"], **evaluate(data, sweep))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    rows = list(export(args.folder, args.sweep))
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
