"""Choose the number of branches using only draft scores and committed tokens.

Price one 15-node round at 1. Sweep relative overhead for a 31-node round.
The hindsight result reads the whole trajectory. All other decisions use only
information available when dispatching that round. No time is measured here.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read
from .fork import pack, paths, progress_on_reference
from .paired import export
from .tree_replay import tables

SOURCES = (
    "b7fcbc9b4ae015a85d106868b0661769e24d860b1d8b17a95eae137dc26901a4",
    "de38387f001778fdcbc9a45d1683ed22f8ab2390644f5337edeb28d5de9d88d9",
    "ec3a04346c260444bd99a59a5f569891c00df1c5eb592dec32e3e37f74c7b19f",
    "45305721bea8cc58545fa20ad675e050e51cc05896e464500f7fb05293f25d87",
)
PENALTIES = (0, 2, 5, 8, 10, 12, 15, 20, 30)


def expected_gain(scores):
    """Each reachable prefix contributes its probability once. Include the bonus."""
    if (scores.ndim != 4 or scores.size(1) < 6 or scores.size(2) != scores.size(3)
            or not torch.isfinite(scores).all()):
        raise ValueError("Invalid score matrix")
    _, logp, _ = paths(scores, alternatives=2)
    ranked = logp.flatten(1).topk(31, dim=1).values.exp()
    return ranked[:, 15:].sum(1)/(1 + ranked[:, :15].sum(1))


def carry(scores, committed, lanes):
    """Re-root the old grid at the token actually emitted by the verifier.

    The new anchor can come from a rejected branch. Use only its row in the
    previous shortlist. At least six old slots must remain to price 31 nodes.
    """
    n, d, k, _ = scores.shape
    if committed.shape != (n,) or lanes.shape != (n,) or committed.min() < 1:
        raise ValueError("One positive advance and committed ID per start required")
    out = torch.full((n,), -1., dtype=torch.float32)
    for step in range(1, d-5):
        rows = ((committed == step) & (lanes >= 0) & (lanes < k)).nonzero().flatten()
        if not len(rows):
            continue
        tail = scores[rows, step:].clone()
        tail[:, 0] = scores[rows, step, lanes[rows]][:, None]
        out[rows] = expected_gain(tail)
    return out


def properties(data):
    scores, target = data["scores"], data["target"]
    n, d = scores.shape[:2]
    if (target.shape != (n, d) or target.min() < -1 or target.max() >= scores.size(-1)
            or not torch.isfinite(scores).all()):
        raise ValueError("Bad reference or table")
    remaining = torch.arange(n, 0, -1)
    step, reused = [], []
    for width in (15, 31):
        tree = pack(scores, width, alternatives=2, path_order=True)
        advance = progress_on_reference(tree, target, remaining)
        # After n accepted tokens including the correction or bonus, position
        # n-1 is public. A bonus past the last slot leaves no remaining tail.
        lane = target.gather(1, (advance-1).clamp_max(d-1)[:, None]).squeeze(1)
        step.append(advance.tolist())
        reused.append(carry(scores, advance, lane).tolist())
    if any(a > b for a, b in zip(*step)):
        raise ValueError("The wider tree removed a retained prefix")
    return step, expected_gain(scores).tolist(), reused


def route(step, gains, carried, policy, overhead):
    """Choose the arm before reading its realized advancement or feedback."""
    if policy not in ("fixed15", "fixed31", "current", "lag", "reroot") or overhead < 0:
        raise ValueError("Unregistered routing policy")
    at = rounds = wide = reused = 0
    previous, tail = 0., -1.
    while at < len(gains):
        gain = previous
        if policy == "current":
            gain = gains[at]
        elif policy == "reroot" and tail >= 0:
            gain = tail
            reused += 1
        use = int(policy == "fixed31" or (policy != "fixed15" and gain > overhead/100))
        wide += use
        rounds += 1
        amount = step[use][at]
        if not 0 < amount <= len(gains)-at:
            raise ValueError("Invalid step")
        previous, tail = gains[at], carried[use][at]
        at += amount
    return dict(rounds=rounds, wide=wide, reused=reused, cost100=100*rounds+overhead*wide)


def hindsight(step, overhead):
    """An unattainable lower bound on the cost of walking the fixed answer."""
    n = len(step[0])
    best = [(0, 0, 0)]*(n+1)
    for i in range(n-1, -1, -1):
        choices = []
        for arm in (0, 1):
            cost, rounds, wide = best[i+step[arm][i]]
            choices.append((cost+100+arm*overhead, rounds+1, wide+arm))
        best[i] = min(choices)
    cost, rounds, wide = best[0]
    return dict(rounds=rounds, wide=wide, reused=0, cost100=cost)


def evaluate(table):
    step, gains, saved = properties(table)
    for p in PENALTIES:
        limit = hindsight(step, p)
        yield dict(overhead=p, method="hindsight", **limit)
        for name in ("fixed15", "fixed31", "current", "lag", "reroot"):
            result = route(step, gains, saved, name, p)
            if result["cost100"] < limit["cost100"]:
                raise RuntimeError("Policy cost below hindsight lower bound")
            yield dict(overhead=p, method=name, **result)


def inputs(folders):
    if tuple(sha_file(d/"study.json") for d in folders) != SOURCES:
        raise ValueError("Different grid or prompt order")
    for index, folder in enumerate(folders):
        start, count = (1, 10) if index % 2 == 0 else (11, 20)
        if index < 2:
            for i, (_, data) in enumerate(tables(folder), start):
                yield "dspine", 15, i, data
        else:
            files = read(folder/"study.json")["tables"]
            for i in range(start, start+count):
                f = folder/f"scores-{i:02d}.pt"
                if sha_file(f) != files[f.name]:
                    raise ValueError("Changed DSpark table")
                data = torch.load(f, weights_only=True, map_location="cpu")
                for depth in (7, 11, 15):
                    yield "dspark", depth, i, data[depth, "recursive"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", type=Path, nargs=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for model, d, i, table in inputs(args.folders):
        rows.extend(dict(model=model, depth=d, prompt=i, **r) for r in evaluate(table))
    if len(rows) != 4*30*6*len(PENALTIES):
        raise ValueError("Incomplete replay")
    f = args.out/"adaptive.csv"
    f.write_text(export(rows))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"],
               inputs=SOURCES, sha256=sha_file(f), rows=len(rows)))


if __name__ == "__main__":
    main()
