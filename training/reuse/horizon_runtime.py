"""Check restored Compact variants on frozen validation prefixes before timing."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import read, snapshot, target_model
from .horizon_graph import ARMS, check, methods
from .horizon_load import load_pair
from .horizon_probe import window
from .horizon_steps import SOURCES
from .paired import export
from .selection import consecutive, selection_panel


@torch.inference_mode()
def probe(models, target, panel):
    """The training selection windows contain at most seven observed labels."""
    drafts = methods(models, target, capture=False)
    c = models["parent"].c
    for i, (features, anchor, truth) in enumerate(panel):
        if not 1 <= len(truth) <= 7:
            raise ValueError("Expected only the recorded first seven labels")
        n = len(features[0])
        tokens = anchor.new_zeros((1, n+1))
        tokens[0, n] = anchor[0]
        output = SimpleNamespace(hidden_states={j+1: v.unsqueeze(0)
                                 for j, v in zip(c.taps, features, strict=True)})
        status = check(drafts, tokens, output, n)
        for arm in ARMS:
            d = drafts[arm+"/chain"]
            ids = d.propose(tokens, n)[0].ids[0]
            _, fresh = window(d, features, anchor)
            fresh = fresh[:len(ids)]
            paths = drafts[arm+"/tree"]
            proposed = paths.propose(tokens, n)[0].ids[0]
            parents = paths.refiner.tree.parent[0].tolist()
            children = {(p, token): k for k, (p, token) in enumerate(zip(parents, proposed.tolist()), 1)}
            parent, tree_hits = 0, 0
            for token in truth.tolist():
                parent = children.get((parent, token))
                if parent is None:
                    break
                tree_hits += 1
            chain_hits, first, both, _, possible = consecutive(ids[:7], truth).tolist()
            direct_hits = int(consecutive(fresh[:7], truth)[0])
            yield dict(window=i, arm=arm, possible=possible, chain_hits=chain_hits,
                       first=first, both=both, tree_hits=tree_hits, direct_hits=direct_hits,
                       changed=int((fresh != ids).sum()), **status)


def parity(rows):
    """Qualify exact deployed predictions independently of the training score."""
    if not rows:
        raise ValueError("Missing predictions")
    for r in rows:
        width = ARMS[r["arm"]][1]
        if type(r["changed"]) is not int or not 0 <= r["changed"] <= width:
            raise ValueError("Invalid token difference count")
    mismatches = sum(r["chain_hits"] != r["direct_hits"] for r in rows)
    altered = sum(r["changed"] > 0 for r in rows)
    return dict(exact=not (mismatches or altered), changed_windows=altered, different_hits=mismatches)


def reconcile(rows, receipt, size=128):
    expected = [(i, arm) for i in range(size) for arm in ARMS]
    if [(r["window"], r["arm"]) for r in rows] != expected:
        raise ValueError("Incomplete probe or different method order")
    report = {}
    for arm in ARMS:
        chosen = [r for r in rows if r["arm"] == arm]
        totals = Counter()
        for r in chosen:
            if (any(not 0 <= r[k] <= r["possible"] <= 7 for k in ("chain_hits", "tree_hits", "direct_hits"))
                    or not 1 <= r["full_tree_depth"] <= 15):
                raise ValueError("Invalid measured advance or tree depth")
            for k in ("possible", "chain_hits", "tree_hits", "direct_hits", "changed"):
                totals[k] += r[k]
        key = "fifteen" if arm == "limited" else arm
        ref = receipt["initial"]["seven"] if arm == "parent" else receipt["final"][key]
        if (ref["windows"], ref["possible"], ref["matched"]) != (size, totals["possible"], totals["direct_hits"]):
            raise ValueError("Training validation and reloaded model disagree")
        report[arm] = dict(**totals, **parity(chosen))
    return report


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "match", "features", "pair", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--parent", choices=SOURCES, required=True)
    p.add_argument("--dense", type=Path)
    args = p.parse_args()
    models, evidence = load_pair(args, pilot=True)
    print("LOADED", evidence, flush=True)
    data = args.root/"data/local-round1"/"validation-selection.jsonl"
    with closing(RegeneratedRows(data, split="validation_selection", revision=TARGET)) as valid:
        panel = selection_panel(args.features, valid, "cpu")
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    rows = list(probe(models, target, panel))
    totals = reconcile(rows, read(args.pair/"complete.json"))
    args.out.mkdir(exist_ok=False, parents=True)
    path = args.out/"windows.csv"
    path.write_text(export(rows))
    exact = all(t["exact"] for t in totals.values())
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"], pair=evidence, totals=totals, sha256=sha_file(path),
               chain_parity=exact))
    print("CHECKED", totals)
    if not exact:
        raise ValueError("The deployed chain and the direct model differ. Review windows.csv.")


if __name__ == "__main__":
    main()
