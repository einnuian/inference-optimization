"""Check validation order and count distinct targets exposed by nested anchor draws."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path


from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .diagnostic import read_compact
from .overlap import sample_positions
from .selection import selection_panel, validate_rollout
from .supervision import selection
from .train import BATCH, SEED, STEPS, check_data


def counts(n, cuts, slots=7):
    if not cuts or not 0 <= min(cuts) <= max(cuts) < n or len(set(cuts)) != len(cuts):
        raise ValueError("Expected distinct cuts inside an answer")
    total = distinct = end = 0
    for a in sorted(cuts):
        stop = min(n, a + slots)
        total += stop - a
        distinct += stop - max(a, end)
        end = stop
    return len(cuts), total, distinct


def coverage(train):
    order = selection(train, BATCH * STEPS)
    print("ORDER", digest(order), len(order))
    settings = [("matched", n) for n in (64, 128, 256, 512)] + [("assistant", 512)]
    totals = {s: [0,0,0] for s in settings}
    tokens = 0
    for cursor, index in enumerate(order):
        row = train[index]
        n = len(row["completion_ids"])
        tokens += n
        cuts = sample_positions(n, 512, SEED, cursor, "matched")
        for rule, cap in settings:
            use = cuts[:cap] if rule == "matched" else sample_positions(n, cap, SEED, cursor, rule)
            dest = totals[rule,cap]
            dest[:] = [x+y for x, y in zip(dest, counts(n, use))]
        if cursor+1 in (2048,8192,18432):
            for key, values in totals.items():
                print("COVERAGE", cursor+1, *key, tokens, *values)
    if totals["matched",64][:2] != [1167256,8105875]:
        raise ValueError("Original sampling counts changed")


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "features", "compact", "replay"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(folder, train, valid)
        panel = selection_panel(args.features, valid, "cpu")
        print("SELECTION", len(panel))
        coverage(train)
    model_name, model, sha = read_compact(args.compact)
    original = read(args.replay/"complete.json")
    if model_name != "prefix-2304" or original["revisions"][model_name] != sha:
        raise ValueError("Changed baseline weights")
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    metrics = validate_rollout(model, target, panel, lambda: False)
    print("BASELINE", metrics)
    print("SAVED", original["summary"]["selection/"+model_name])


if __name__ == "__main__":
    main()
