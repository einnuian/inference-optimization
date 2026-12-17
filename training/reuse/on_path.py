"""Locate failures along an unchanged seven-slot proposal.

The scoring procedure uses Qwen's labels only after the whole block has
been proposed. The two hypothetical corrections retain the original position
scores and change only the predecessor supplied to the first-order head.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

import torch

from .length_routes import checked, table
from .decode import slot_bias

ORIGINAL = "fecacbf724663105e7db01b26157b8516c73f471485a92a092c0ee4b06e41424"
PAIRED = "291866d194d870a60f4e905f10af19282d9680c4321c7868b7502fe59e1b2bc5"


def stopped(bits):
    """Return the length before the first failure."""
    if not 1 <= len(bits) <= 7 or not set(bits) <= {0, 1}:
        raise ValueError("Expected one to seven binary predictions")
    return next((i for i, value in enumerate(bits) if value == 0), len(bits))


def give(bits, index):
    """Count a supplied correct token and follow the model until its next miss."""
    return stopped([1 if i == index else x for i, x in enumerate(bits)])


def ideal(bits):
    n = stopped(bits)
    return dict(
        matches=n,
        supply_first=give(bits, 0),
        supply_one_error=give(bits, n),
        correct_given_previous=sum(bits),
        slots=len(bits),
    )


@torch.inference_mode()
def rank_path(head, block, previous, greedy):
    """Recompute each transition using the true preceding token at batch size one."""
    if (
        block.base is None
        or block.base.ndim != 3
        or block.base.size(0) != 1
        or block.ids.shape != block.base.shape[:2]
        or not 1 <= len(greedy) <= min(7, block.base.size(1))
        or previous.ndim != 1
        or not len(previous)
        or (head is not None and head.markov_head_type != "vanilla")
    ):
        raise ValueError("Expected one first-order block and its anchor")
    last = previous[:1]
    labels = last.new_tensor(greedy)
    ranks = []
    for j, token in enumerate(greedy):
        row = block.base[:, j]
        if head is not None:
            row = row + slot_bias(head, last, j)
        scores = row[0]
        if not 0 <= token < len(scores) or not torch.isfinite(scores).all():
            raise ValueError("Invalid label or nonfinite scores")
        # The lowest global token ID wins a tie under argmax.
        rank = 1 + int((scores > scores[token]).sum()) + int((scores[:token] == scores[token]).sum())
        ranks.append(rank)
        last = labels[j : j + 1]
    direct = stopped((block.ids[0, : len(labels)] == labels).long().tolist())
    if direct != stopped([int(x == 1) for x in ranks]):
        raise ValueError("Conditioned path did not recover the recursive match length")
    return ranks


def interventions(ranks):
    if any(type(x) is not int or not 1 <= x <= 151936 for x in ranks):
        raise ValueError("Invalid token ranks")
    bits = [int(x == 1) for x in ranks]
    row = ideal(bits)
    n = row["matches"]
    second = n < len(bits) and ranks[n] == 2
    # Equal node counts. Either follow the top two root choices greedily
    # or place one second-choice leaf at every step of the main chain.
    row["root_pair"] = row["supply_first"] if ranks[0] <= 2 else 0
    row["side_leaves"] = n + int(second)
    return row


def old_patterns(file):
    """Retain only full windows where recorded and greedy Qwen labels agree."""
    bins = Counter()
    rows = [json.loads(s) for s in checked(file, ORIGINAL).splitlines()]
    group_ids = set()
    for row in rows:
        if row["panel"] != "additional":
            continue
        if row["group"] in group_ids:
            raise ValueError("Repeated validation conversation")
        group_ids.add(row["group"])
        if row["agreement"] != 7 or row["length"] != 7 or row["recorded"] != 7:
            continue
        for model, scores in row["models"].items():
            bits = scores["forced"]
            if stopped(bits) != scores["hits"]:
                raise ValueError("Recorded transitions differ from recursive predictions")
            bins[model, "".join(map(str, bits))] += 1
    if len(group_ids) != 256:
        raise ValueError("Expected one window from each additional group")
    for (model, pattern), count in sorted(bins.items()):
        yield dict(model=model, predictions=pattern, windows=count)


def aligned(root):
    bins = {}
    data = checked(root / "conditional-hits-14371435.csv", PATTERNS)
    for row in csv.DictReader(io.StringIO(data)):
        method = row["model"]
        values = ideal(list(map(int, row["predictions"])))
        stats = bins.setdefault(method, Counter())
        count = int(row["windows"])
        stats["windows"] += count
        for key, value in values.items():
            stats[key] += value * count
    for model, stats in bins.items():
        if stats["windows"] != 166 or stats["slots"] != 1162:
            raise ValueError("Mismatched fully aligned windows")
        yield dict(model=model, **stats)


def stages(root):
    """A generous ceiling preserves all windows that already start correctly."""
    metrics = {}
    data = checked(root / "paired-14372413.csv", PAIRED)
    for row in csv.DictReader(io.StringIO(data)):
        if row["panel"] == "additional":
            metrics.setdefault(row["model"], {})[row["metric"]] = row
    for model, rows in sorted(metrics.items()):
        first = rows["prefix_1"]
        n = int(first["n"])
        hits = [int(rows["prefix_" + str(j)]["total"]) for j in range(1, 8)]
        total = int(rows["matched_prefix"]["total"])
        if n != 256 or sum(hits) != total or hits != sorted(hits, reverse=True):
            raise ValueError("Inconsistent label counts")
        yield dict(
            model=model,
            windows=n,
            **{f"through_{j}": k for j, k in enumerate(hits, 1)},
            later=sum(hits[1:]),
            total=total,
            rescue_failed_starts_ceiling=total + 7 * (n - hits[0]),
        )


def live(features, replay):
    from ..candidate_retention import sha_file
    from .artifacts import read
    from .paired import load
    from .selection import FEATURES

    if sha_file(features / "complete.json") != FEATURES:
        raise ValueError("Use the original 384 validation windows")
    rows = load([features, replay])
    for model in sorted(read(replay / "complete.json")["revisions"]):
        for panel in ("selection", "additional"):
            counts = Counter()
            for row in rows:
                if row["panel"] != panel:
                    continue
                s = row["models"][model]
                ranks = s.get("greedy_ranks", [])
                if len(ranks) != row["length"]:
                    raise ValueError("Regenerate the replay with --trace-ranks")
                record = interventions(ranks)
                if record["matches"] != s["hits"]:
                    raise ValueError("Invalid conditional ranks")
                counts["windows"] += 1
                counts.update(record)
            if counts["windows"] != (128 if panel == "selection" else 256):
                raise ValueError("Use the complete 384-window panel")
            yield dict(panel=panel, model=model, **counts)


PATTERNS = "02f7298bb37b6e2820527eb03698e7ac36fed377813843a6cfff6aad44af8ea9"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    view = p.add_mutually_exclusive_group()
    view.add_argument("--export", type=Path, help="predictions.jsonl of job 14371435")
    view.add_argument("--aligned", action="store_true")
    view.add_argument("--replay", type=Path, help="Replay with exact greedy predecessor ranks")
    args = p.parse_args()
    if args.export:
        out = old_patterns(args.export)
    elif args.aligned:
        out = aligned(args.root)
    elif args.replay:
        out = live(args.root, args.replay)
    else:
        out = stages(args.root)
    print(table(out), end="")
