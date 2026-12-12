"""Measure accepted branch intervals using verified prefix grids.

Count cache moves only if another verification follows. Distinguish the
ordinary gather of every accepted row from the smaller set of source
positions that actually differ from the next contiguous cache layout.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read
from .extension import visits
from .fork import pack, progress_on_reference
from .paired import export
from .trajectory import TRACE_SHA
from .tree import segments
from .tree_replay import tables
from .wide import prefix_maps


def accepted_rows(tree, labels):
    hits = tree.lane == labels.gather(1, tree.depth-1)
    matches = (~tree.visible | hits[:, None, :]).all(-1)
    return torch.nn.functional.pad(matches, (1, 0), value=True)


def movement(steps, selected, ordered):
    rounds = visits(steps)
    old_count = old_dirty = tail_count = moves = 0
    for i in rounds[:-1]:
        a = selected[i].nonzero().flatten().tolist()
        b = ordered[i].nonzero().flatten().tolist()
        if len(a) != steps[i] or len(b) != steps[i]:
            raise ValueError("Unverified path")
        old_count += len(a)
        old_dirty += sum(k != j for k, j in enumerate(a))
        _, _, tail = segments(b)
        tail_count += tail
        moves += int(tail > 0)
    return dict(rounds=len(rounds), updates=max(0, len(rounds)-1), gathered=old_count,
                changed_rows=old_dirty, side_updates=moves, side_rows=tail_count)


def compare(data, *, sweep=False):
    s, labels, baseline = data["scores"], data["target"], data["chain"]
    if (s.shape != (len(labels), 15, 16, 16) or not torch.isfinite(s).all()
            or labels.shape != (len(baseline), 15) or labels.min() < -1 or labels.max() > 15):
        raise ValueError("Unexpected grid")
    remaining = torch.arange(len(labels), 0, -1)
    primary = prefix_maps(s.argmax(-1)).squeeze(-1)
    if torch.minimum(remaining, (primary == labels).int().cumprod(1).sum(1)+1).tolist() != baseline:
        raise ValueError("Different reference trajectory")
    for rows in (7, 11, 15, 23, 31):
        for temp in ((.5, 1., 1.5, 2.) if sweep and rows == 15 else (1.,)):
            first = pack(s, rows, alternatives=2, temperature=temp)
            second = pack(s, rows, alternatives=2, temperature=temp, path_order=True)
            old = accepted_rows(first, labels)
            new = accepted_rows(second, labels)
            steps = progress_on_reference(second, labels, remaining)
            if not torch.equal(old.sum(1), new.sum(1)) or not torch.equal(
                    steps, torch.minimum(old.sum(1), remaining)):
                raise ValueError("Reordering changed the accepted path length")
            yield dict(nodes=rows, temperature=temp, anchors=len(labels),
                       baseline=len(visits(baseline)), **movement(steps.tolist(), old, new))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = args.folder/"study.json"
    start = 1 if read(receipt)["reference"] == TRACE_SHA else 11
    results = []
    for i, (_, table) in enumerate(tables(args.folder, args.sweep), start):
        results.extend(dict(prompt=i, **v) for v in compare(table, sweep=args.sweep))
    f = args.out/"movements.csv"
    f.write_text(export(results))
    write_json(args.out/"summary.json", dict(study=sha_file(receipt), sha256=sha_file(f),
               release=os.environ["REUSE_COMMIT"], source=args.folder.parent.name))


if __name__ == "__main__":
    main()
