"""Compare fixed tree policies to independent best-first search on stored grids."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read
from .extension import visits
from .fork import pack, progress_on_reference
from .frontier import certificate, refine
from .paired import export
from .trajectory import TRACE_SHA
from .tree_replay import best_first, tables
from .wide import prefix_maps


def exact(logp, labels, rows):
    """Use a heap independent of the parallel path composition and packing code."""
    mass, progress = [], []
    if len(labels) != len(logp):
        raise ValueError("Unpaired reference labels")
    for i, (table, target) in enumerate(zip(logp.tolist(), labels.tolist())):
        paths = best_first(table, rows)
        def probability(path):
            return math.exp(sum(table[t][prev][nxt] for t, (prev, nxt) in
                                enumerate(zip((0,)+path, path))))
        mass.append(sum(map(probability, paths)))
        accepted = sum(path == tuple(target[:len(path)]) for path in paths)
        progress.append(min(accepted+1, len(labels)-i))
    return torch.tensor(mass, dtype=torch.float64), torch.tensor(progress)


def measure(data, rows=15):
    scores, y = data["scores"], data["target"]
    n = len(data["chain"])
    if (scores.shape != (n, 15, 16, 16) or not torch.isfinite(scores).all()
            or not n or y.shape != (n, 15) or y.min() < -1 or y.max() >= 16
            or rows != 15):
        raise ValueError("Invalid transition grid")
    remaining = torch.arange(n, 0, -1)
    logp = scores.double().log_softmax(-1)
    optimum, heap = exact(logp, y, rows)
    def chain(ok):
        return torch.minimum(1+ok.long().cumprod(1).sum(1), remaining)
    greedy = chain(prefix_maps(scores.argmax(-1)).squeeze(-1) == y)
    if greedy.tolist() != data["chain"]:
        raise ValueError("Changed greedy trajectory")
    def result(name, values, cert=None):
        path = visits(values.tolist())
        out = dict(method=name, anchors=n, rounds=len(path), advances=int(values.sum()),
                   shorter=int((values < heap).sum()), longer=int((values > heap).sum()),
                   certified="", certified_visits="", gap="", bound="", score="")
        if cert is not None:
            delta = optimum-cert.mass
            if ((delta < -1e-9).any() or (delta > cert.upper + 1e-9).any()
                    or (delta[cert.optimal()] > 2e-9).any()):
                raise ValueError("The heap and bound disagree")
            out.update(certified=int(cert.optimal().sum()),
                       certified_visits=int(cert.optimal()[path].sum()),
                       gap=float(delta.clamp_min(0).sum()), bound=float(cert.upper.sum()),
                       score=float(cert.mass.sum()))
        return out
    arms = [result("chain", greedy), result("lane-oracle", chain(y >= 0)), result("heap", heap)]
    arms[-1]["score"] = float(optimum.sum())
    initial = pack(scores, rows)
    improved = refine(initial, scores)
    for name, tree in (("single", initial), ("double", pack(scores, rows, alternatives=2)),
                       ("once", improved), ("twice", refine(improved, scores))):
        arm = result(name, progress_on_reference(tree, y, remaining), certificate(tree, logp))
        arms.append(arm)
    return arms


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = args.folder/"study.json"
    start = 1 if read(receipt)["reference"] == TRACE_SHA else 11
    result = []
    for i, (_, table) in enumerate(tables(args.folder), start):
        result.extend(dict(prompt=i, **r) for r in measure(table))
    f = args.out/"frontier.csv"
    f.write_text(export(result))
    write_json(args.out/"summary.json", dict(study=sha_file(receipt), sha256=sha_file(f),
               release=os.environ["REUSE_COMMIT"], source=args.folder.parent.name))


if __name__ == "__main__":
    main()
