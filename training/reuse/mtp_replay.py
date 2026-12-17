"""Compare two tree proposals with the trained compact draft on frozen prefixes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read, snapshot, target_model
from .best import reference
from .compact import CompactDraft
from .decode import decode_head
from .diagnostic import hit_length, read_compact
from .fork import progress_on_reference
from .grid import label
from .mtp_tree import propose
from .paired import export, load
from .readout import frames


def evaluate(head, base, anchor, truth, chain, *, ranking=False):
    """Each alternative has a distinct position among the 16 shortlisted IDs."""
    results = {"full": hit_length(chain, truth)}
    for mode in ("parallel", "recursive"):
        grid = propose(head, base, anchor, mode)
        ids = grid.chain()[0].tolist()
        if mode == "recursive" and ids != chain:
            raise ValueError("The dense greedy path disappeared")
        results[mode+"-chain"] = hit_length(ids, truth)
        gold = label(grid.candidates[0], truth)[None]
        for rows, keep in [(7, 0), (15, 0), (15, 7)]:
            tree = grid.tree(rows, keep)
            step = progress_on_reference(tree, gold, base.new_tensor([len(truth)+1], dtype=torch.long))
            n = int(step)-1
            if keep == 7 and n < results[mode+"-chain"]:
                raise ValueError("A retained path was lost")
            key = f"{mode}-{rows}" + ("-protected" if keep else "")
            results[key] = n
        if ranking and mode == "recursive":
            for width in (15, 31):
                for divisor in (1, 2):
                    tree = reference((grid.scores.float()/divisor).log_softmax(-1), width)
                    # One extra slot makes progress minus one the number of matched
                    # edges, even when the entire reference fits inside the tree.
                    step = progress_on_reference(tree, gold, gold.new_tensor([len(truth)+1]))
                    results[f"best-{width}-t{divisor}"] = int(step)-1
    return results


def aggregate(data, trials=4000, *, control="full"):
    cases = len(data)
    if not data or trials < 100 or len({r["group"] for r in data}) != cases:
        raise ValueError("Require one observation per group")
    rng = np.random.default_rng(20261212)
    wt = rng.multinomial(cases, np.full(cases, 1/cases), size=trials)
    names = set(data[0]["hits"])
    if control not in names or any(set(row["hits"]) != names for row in data):
        raise ValueError("Missing paired control or changed methods")
    baseline = np.asarray([r["hits"][control] for r in data])
    length = np.asarray([r["length"] for r in data])
    out = []
    for method in sorted(data[0]["hits"]):
        h = np.asarray([r["hits"][method] for r in data])
        if (h < 0).any() or (h > length).any() or (length > 7).any() or (length < 1).any():
            raise ValueError("Invalid accepted prefix")
        delta = h-baseline
        lo, hi = np.quantile((wt @ delta)/cases, [.025, .975])
        record = dict(method=method, groups=cases, total=int(h.sum()), mean=float(h.mean()),
                      delta=float(delta.mean()), low=float(lo), high=float(hi),
                      gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
        for j in (1, 2, 3, 7):
            record["hits_"+str(j)] = int((h >= j).sum())
            record["eligible_"+str(j)] = int((length >= j).sum())
        out.append(record)
    return out


def ranking_summary(data):
    """Separate the effects of search, number of candidates and score scaling."""
    contrasts = {
        "full": ("full", "recursive-15", "best-15-t1", "best-15-t2", "best-31-t1", "best-31-t2"),
        "recursive-15": ("best-15-t1", "best-15-t2", "best-31-t2"),
        "best-15-t1": ("best-15-t2", "best-31-t1"),
        "best-15-t2": ("best-31-t2",),
        "best-31-t1": ("best-31-t2",),
    }
    records = []
    for ref, names in contrasts.items():
        scores = aggregate(data, 10000, control=ref)
        other = {x["method"]: x for x in scores}
        for name in names:
            records.append(dict(control=ref, control_total=other[ref]["total"], **other[name]))
    return records


def run(model, target, folder, labels, name, *, ranking=False):
    wrapper = CompactDraft(model, target, "fresh")
    stream = frames(folder)
    data, mismatches = [], defaultdict(int)
    for label_row in labels:
        frame = next(stream)
        if frame["id"] != label_row["id"] or len(frame["greedy"]) != label_row["length"]:
            raise ValueError("Unpaired histories")
        if label_row["panel"] != "additional":
            continue
        history = model.memory(frame["memory"])
        x = frame["previous"][:1]
        z = model(history, x.new_tensor([len(history)]), wrapper.embed(x))
        base = wrapper.logits(z)
        chain = decode_head(wrapper, base, x)[0].tolist()
        hits = evaluate(wrapper.markov_head, base, x, frame["greedy"], chain, ranking=ranking)
        r = label_row["models"][name]
        mismatches["prefix"] += int(hits["full"] != r["hits"])
        mismatches["first"] += int(bool(hits["full"]) != bool(r["hits"]))
        n = hit_length(base[0].argmax(-1).tolist(), frame["greedy"])
        mismatches["base"] += int(n != r["base_hits"])
        data.append(dict(group=label_row["group"], length=label_row["length"], hits=hits))
        if len(data) % 64 == 0:
            print("Comparisons", len(data), dict(mismatches), flush=True)
    if next(stream, None) is not None or len(data) != 256:
        raise ValueError("Incomplete replay")
    return (ranking_summary(data) if ranking else aggregate(data)), dict(mismatches)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ranking", action="store_true")
    for arg in ("root", "features", "replay", "compact", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    name, model, h = read_compact(args.compact)
    names = {"prefix-2304"}
    if args.ranking:
        names.update({"prefix-256", "prefix-gate-token-64-256", "prefix-gate-context-64-256",
                      "prefix-aligned-64-256", "prefix-same-row-64-256", "prefix-matched-512-256",
                      "prefix-spread-64-256"})
    if name not in names or read(args.replay/"complete.json")["revisions"].get(name) != h:
        raise ValueError("Weights differ from reference replay")
    labels = load([args.features, args.replay])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    results, mismatches = run(model, target, args.features, labels, name, ranking=args.ranking)
    write_json(args.out/"checks.json", mismatches)
    if any(mismatches.values()):
        raise ValueError("Reproduce the compact control before reporting a change")
    file = args.out/"tree.csv"
    file.write_text(export(results))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], checkpoint=h, model=name,
               ranking=args.ranking, features=sha_file(args.features/"complete.json"),
               replay=sha_file(args.replay/"complete.json"), checks=sha_file(args.out/"checks.json"),
               sha256=sha_file(file)))


if __name__ == "__main__":
    main()
