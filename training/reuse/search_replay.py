"""Trace committed cache rows for unrestricted trees, with fixed Qwen answers."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .adaptive import SOURCES, inputs
from .best import search_tree
from .extension import visits
from .fork import progress_on_reference
from .movements import accepted_rows
from .paired import export
from .tree import contiguous_pair


def movement(scores, labels, nodes):
    if (scores.ndim != 4 or scores.shape[:2] != labels.shape or nodes not in (15, 31)
            or not len(scores) or labels.min() < -1 or labels.max() > 15):
        raise ValueError("Invalid candidate evidence")
    tree = search_tree(scores, nodes)
    selected = accepted_rows(tree, labels)
    advance = progress_on_reference(tree, labels, torch.arange(len(labels), 0, -1)).tolist()
    route = visits(advance)
    count = Counter()
    for i in route[:-1]:
        rows = selected[i].nonzero().flatten().tolist()
        if len(rows) != advance[i]:
            raise ValueError("Unexpected committed path")
        count["baseline_rows"] += len(rows)
        pieces = contiguous_pair(rows)
        if pieces is None:
            count["gather"] += 1
            count["copied"] += len(rows)
        else:
            first, src, tail = pieces
            if rows != [*range(first), *range(src, src+tail)]:
                raise ValueError("Changed committed state")
            count["one_copy" if tail else "in_place"] += 1
            count["copied"] += tail
            count["clone"] += tail if first+tail > src else 0
    return dict(nodes=nodes, starts=len(labels), rounds=len(route), updates=len(route)-1,
                in_place=count["in_place"], one_copy=count["one_copy"], gather=count["gather"],
                baseline_rows=count["baseline_rows"], copied=count["copied"], clone=count["clone"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("folders", type=Path, nargs=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for model, depth, prompt, table in inputs(args.folders):
        for nodes in (15, 31):
            record = movement(table["scores"], table["target"], nodes)
            rows.append(dict(model=model, depth=depth, prompt=prompt, **record))
    if len(rows) != 240 or sum(row["starts"] for row in rows) != 8*3117:
        raise ValueError("Expected the 30 registered answers for every policy")
    output = args.out/"movement.csv"
    output.write_text(export(rows))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], sources=SOURCES,
               sha256=sha_file(output)))


if __name__ == "__main__":
    main()
