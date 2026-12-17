"""Measure proposal drift from folding on the same saved Qwen prefixes."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read, snapshot, target_model
from .compact import CompactDraft
from .copy_tree import accepted, allocate, paths
from .decode import decode_head
from .diagnostic import hit_length
from .folded import Folded
from .history_benchmark import CHECKPOINT, load as load_model
from .mtp_tree import propose
from .paired import export, load
from .readout import frames
from .rounding import platform


def proposal(draft, base, anchor):
    """Require dense and conditional greedy choices to agree for each readout."""
    chain = decode_head(draft, base, anchor)
    grid = propose(draft.markov_head, base, anchor, "recursive")
    if not torch.equal(chain, grid.chain()):
        raise ValueError("Changed a greedy predecessor")
    tree = paths(grid, 31)
    if len(tree) != 31 or len(set(tree)) != len(tree):
        raise ValueError("Incomplete tree")
    return chain[0].tolist(), tree


def compare(draft, folded, memory, anchors, embedding, token):
    """Use exactly the same seven latent vectors before querying either head."""
    m = draft.model
    if folded.model is not m:
        raise ValueError("Different Compact checkpoint")
    x, _, _, _ = m.mix(memory, anchors, embedding)
    direct = draft.head(m.final(m.project(x)))
    narrow = folded(x)
    diff = (direct.float()-narrow.float()).abs()
    if not torch.isfinite(diff).all():
        raise ValueError("Nonfinite scores")
    original, a = proposal(draft, direct, token)
    changed, b = proposal(draft, narrow, token)
    stats = dict(first_same=int(original[0] == changed[0]), chain_same=int(original == changed),
                 slots_same=sum(i == j for i, j in zip(original, changed, strict=True)),
                 common_paths=len(set(a) & set(b)), max_error=float(diff.max()),
                 mean_error=float(diff.mean()))
    return stats, (original, a), (changed, b)


def replay(draft, readout, features, rows):
    results, groups = [], set()
    for frame, row in zip(features, rows, strict=True):
        gold = frame["greedy"]
        if frame["id"] != row["id"] or len(gold) != row["length"]:
            raise ValueError("Changed a prefix or length")
        if row["panel"] != "additional":
            continue
        if row["group"] in groups:
            raise ValueError("Repeated additional group")
        groups.add(row["group"])
        token = frame["previous"][:1]
        memory = draft.model.memory(frame["memory"])
        stats, orig, folded = compare(draft, readout, memory, token.new_tensor([len(memory)]),
                                      draft.embed(token), token)
        item = dict(case=len(results)+1, eligible=len(gold))
        for label, (chain, tree) in zip(("direct", "folded"), (orig, folded), strict=True):
            item[label+"_chain"] = hit_length(chain, gold)
            item[label+"_tree"] = accepted(tree, gold)
            kept = allocate(tree, tuple(chain))
            item[label+"_keep"] = accepted(kept, gold)
            item[label+"_displaced"] = len(set(tree)-set(kept))
            if len(kept) != 31 or item[label+"_keep"] < item[label+"_chain"]:
                raise ValueError("A protected greedy path must cover its original chain")
        if item["direct_chain"] != row["models"]["prefix-2304"]["hits"]:
            raise ValueError("Unfolded control differs from the recorded chain")
        results.append({**item, **stats})
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root", "features", "original", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if read(args.original/"complete.json")["revisions"].get("prefix-2304") != CHECKPOINT:
        raise ValueError("Expected the original Compact at step 2,304")
    rows = load([args.features, args.original])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    draft = CompactDraft(load_model(args.root), target, "fresh")
    folded = Folded(draft.model, draft.head)
    out = args.out/"paired.csv"
    data = replay(draft, folded, frames(args.features), rows)
    if len(data) != 256:
        raise ValueError("Incomplete validation")
    out.write_text(export(data))
    write_json(args.out/"study.json", dict(checkpoint=CHECKPOINT, groups=len(data),
               features=sha_file(args.features/"complete.json"), release=os.environ["REUSE_COMMIT"],
               replay=sha_file(args.original/"complete.json"), folded_bytes=folded.nbytes,
               platform=platform(), sha256=sha_file(out)))
    print("Paired", len(data), "records", sha_file(out), flush=True)


if __name__ == "__main__":
    main()
