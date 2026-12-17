"""Measure one feasible leaf substitution on frozen, prefix-indexed scores.

A future answer is available only to this offline oracle. The costs count
target calls. GPU time needs an independent, timed replay of continuations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

from .extension import visits


@dataclass(frozen=True)
class Move:
    step: int
    longer: bool
    shorter: bool

    def options(self):
        return range(self.step-int(self.shorter), self.step+int(self.longer)+1)


def paths(lanes, parents):
    selected = [()]
    seen = set()
    for lane, p in zip(lanes, parents, strict=True):
        if not 0 <= p < len(selected) or (p, lane) in seen:
            raise ValueError("Expected an ordered tree of distinct siblings")
        seen.add((p, lane))
        selected.append(selected[p]+(lane,))
    return selected[1:]


def possible(selected, truth, room, limit=8, width=16):
    """Return every attainable advance after replacing at most one leaf.

    Only the last `limit` leaves in the original ranking can be removed.
    An admitted edge may extend any retained node, including the root. All
    other nodes stay fixed. With a prefix-closed tree this can change the
    longest matched prefix by at most one. The terminal correction can absorb
    that difference when EOS or the output limit ends the response.
    """
    if (not selected or not truth or room < 1 or limit < 1 or width < 2
            or any(not -1 <= k < width for k in truth)):
        raise ValueError("Invalid swap geometry")
    tree = {()}
    parents = set()
    for path in selected:
        if (not path or path in tree or path[:-1] not in tree or len(path) > len(truth)
                or not 0 <= path[-1] < width):
            raise ValueError("Tree must be prefix closed and correctly ordered")
        tree.add(path)
        parents.add(path[:-1])
    removable = [p for p in selected if p not in parents][-limit:]
    prefix = ()
    for lane in truth[:room]:
        if prefix+(lane,) not in tree:
            break
        prefix += (lane,)
    hits = len(prefix)
    step = min(room, hits+1)
    longer = (step < room and hits < len(truth) and truth[hits] >= 0
              and any(leaf != prefix for leaf in removable))
    shorter = False
    if hits < room and prefix in removable:
        # A replacement must be absent from the old tree and have a retained parent.
        shorter = any(p+(lane,) not in tree for p in tree if p != prefix and len(p) < len(truth)
                      for lane in range(width))
    return Move(step, longer, shorter)


def suffix(moves, costs=None, strategy="base"):
    """Solve a deterministic suffix recurrence. Costs may vary with the prefix."""
    costs = [1]*len(moves) if costs is None else list(costs)
    if len(costs) != len(moves) or any(not math.isfinite(c) or c <= 0 for c in costs):
        raise ValueError("Supply a positive finite cost per prefix")
    total = [0]*(len(moves)+1)
    for i in range(len(moves)-1, -1, -1):
        row = moves[i]
        options = row.options()
        if min(options) < 1 or max(options) > len(moves)-i:
            raise ValueError("Move crosses the remaining answer")
        if strategy == "oracle":
            tail = min(total[i+k] for k in options)
        elif strategy == "longest":
            tail = total[i+max(options)]
        elif strategy == "base":
            tail = total[i+row.step]
        else:
            raise ValueError(strategy)
        total[i] = costs[i]+tail
    return total


def differences(moves, costs=None):
    """Edit one decision on the original route, then resume the original policy."""
    base = suffix(moves, costs)
    for i in visits([x.step for x in moves]):
        row = moves[i]
        for k in row.options():
            if k != row.step:
                yield i, k-row.step, base[i+row.step]-base[i+k]


def measure(moves):
    out = Counter(starts=len(moves), checks=suffix(moves)[0], longest=suffix(moves, strategy="longest")[0],
                  oracle=suffix(moves, strategy="oracle")[0])
    for _, change, saved in differences(moves):
        direction = "add" if change > 0 else "drop"
        effect = "save" if saved > 0 else ("tie" if saved == 0 else "lose")
        out[direction+"_"+effect] += 1
        out[direction+"_saved"] += saved
    return out


def table_moves(table, limits=(1, 8, 31)):
    import torch
    from .best import reference
    from .fork import progress_on_reference
    scores, labels = table["scores"], table["target"]
    n = len(scores)
    if scores.shape[:2] != labels.shape or not n:
        raise ValueError("Missing token rows")
    tree = reference(scores.float().log_softmax(-1), 31)
    baseline = progress_on_reference(tree, labels, torch.arange(n, 0, -1, device=scores.device))
    result = {k: [] for k in limits}
    for i, (lanes, parents, truth) in enumerate(zip(tree.lane.tolist(), tree.parent.tolist(),
                                                   labels.tolist(), strict=True)):
        selected = paths(lanes, parents)
        for k in limits:
            result[k].append(possible(selected, truth, n-i, k))
    if any(baseline.tolist() != [x.step for x in v] for v in result.values()):
        raise ValueError("Path and mask accounting disagree")
    return result


def main():
    import torch
    from .adaptive import inputs
    from .paired import export
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs=4)
    args = parser.parse_args()
    rows = []
    seen = set()
    counts = Counter()
    for model, depth, prompt, table in inputs(args.folders):
        key = model, depth, prompt
        if key in seen:
            raise ValueError("Duplicate trajectory")
        seen.add(key)
        counts[model, depth] += len(table["scores"])
        for limit, moves in table_moves(table).items():
            stats = measure(moves)
            rows.append(dict(model=model, depth=depth, prompt=prompt, leaves=limit,
                             **{k: stats[k] for k in ("starts", "checks", "longest", "oracle",
                                                      "add_save", "add_tie", "add_lose", "add_saved",
                                                      "drop_save", "drop_tie", "drop_lose", "drop_saved")}))
    if len(seen) != 120 or len(counts) != 4 or set(counts.values()) != {3117}:
        raise ValueError("Incomplete set of development trajectories")
    print(export(rows), end="")


if __name__ == "__main__":
    main()
