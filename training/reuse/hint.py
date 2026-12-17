"""Measure losses from pruning the first-order vocabulary on fixed greedy answers.

The base-only list may exclude a high scoring successor of the chosen predecessor.
Use one block-wide transition to retrieve an alternative list. Solve the original
first-order scores over the retained IDs. No reference token guides selection.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .decode import decode_head
from .extension import counts, scores, visits
from .pilot import append, load_model
from .trajectory import TRACE_SHA, references
from .wide import restricted


def adjust(head, base, anchor, previous):
    """Compute all slot biases from a tentative block in one dense multiplication."""
    prior = torch.cat((anchor[:, None], previous[:, :-1]), dim=1)
    return base + head.markov_w2(head.markov_w1(prior))


def candidates(head, base, anchor, k, mode, hints=None):
    """Keep k slots per position, counting duplicate IDs only once in the final argmax."""
    if not 1 <= k <= base.size(-1):
        raise ValueError("Invalid shortlist width")
    if mode == "base":
        return base.topk(k, dim=-1, sorted=False).indices
    if mode not in {"shift", "union"} or (mode == "union" and k % 2):
        raise ValueError("Expected shift or evenly split union")
    if hints is None:
        hints = adjust(head, base, anchor, base.argmax(-1))
    if mode == "shift":
        return hints.topk(k, dim=-1, sorted=False).indices
    raw = base.topk(k//2, dim=-1, sorted=False).indices
    adjusted = hints.topk(k//2, dim=-1, sorted=False).indices
    return torch.cat((raw, adjusted), dim=-1)


def predict(head, base, anchor, k=64, mode="union"):
    return restricted(head, base, anchor, candidates(head, base, anchor, k, mode))


def evaluate(model, base, anchor, answer):
    head = model.markov_head
    reference = decode_head(model, base, anchor)
    data = {}
    def add(key, ids, grid=None):
        work = counts(ids.tolist(), answer)
        idx = visits(work)
        r = dict(rounds=len(idx), progress=work, same=int((ids == reference).sum()),
                 identical=int((ids == reference).all(dim=-1).sum()))
        if grid is not None:
            present = (grid == reference[..., None]).any(dim=-1)
            r["covered"] = int(present.sum())
            r["first_covered"] = int(present[:, 0].sum())
            r["complete"] = int(present.all(dim=-1).sum())
        data[key] = r
    add("full", reference)
    ids = base.argmax(-1)
    hints = adjust(head, base, anchor, ids)
    for mode, k in (("base", 64), ("base", 256), ("shift", 64),
                    ("union", 32), ("union", 64), ("union", 128)):
        grid = candidates(head, base, anchor, k, mode, hints)
        result = restricted(head, base, anchor, grid)
        add(f"{mode}-{k}", result, grid)
    # Parallel fixed-point refinement with no top-k provides a second baseline.
    ids = hints.argmax(-1)
    del hints
    for j in range(1, 7):
        if j > 1:
            ids = adjust(head, base, anchor, ids).argmax(-1)
        if j in {1, 2, 4, 6}:
            add(f"jacobi-{j}", ids)
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    inputs = list(references(args.root, path, 128))
    target = target_model(path, device="cpu", disable_mmap=True)
    ckpt, rev = resolve(args.root, "dspark")
    model = load_model(ckpt, "dspark", device="cpu", disable_mmap=True)
    rows = []
    with (args.out/"paths.jsonl").open("x") as f:
        for name, prompt, answer in inputs:
            seq = torch.tensor([prompt+answer])
            starts = torch.arange(len(prompt), seq.size(1)-1)
            out = target.model(input_ids=seq, output_hidden_states=True, use_cache=False)
            features = torch.cat([out.hidden_states[i+1] for i in model.target_layer_ids], dim=-1)
            del out
            base = scores(model, features, seq, starts, 15, "stair")
            data = evaluate(model, base, seq[0, starts], answer)
            del base
            append(f, dict(prompt=name, anchors=len(starts), data=data))
            rows.append(data)
            print(name, {method: vals["rounds"] for method, vals in data.items()}, flush=True)
    summary = {k: sum(r[k]["rounds"] for r in rows) for k in rows[0]}
    write_json(args.out/"study.json", dict(source=TRACE_SHA, target=TARGET, drafter=rev,
               panel=PANEL_SHA, cap=128, trajectories=sha_file(args.out/"paths.jsonl"),
               rounds=summary))
    print("Verifier rounds", summary)


if __name__ == "__main__":
    main()
