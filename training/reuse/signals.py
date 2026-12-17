"""Measure what each weighted loss term asks the shared drafter to learn.

This is a read-only diagnostic. All four gradients use the same student
weights, training turns, positions and frozen Qwen outputs. No optimizer
steps, clipping or changes to a training checkpoint are involved.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import math
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, snapshot, target_model
from .overlap import (CE, CONFIDENCE, L1, OverlapDraft, components, prepare_turn,
                      sample_positions, slot_weights)
from .paired import export
from .supervision import loss_and_stats, selection
from .train import ANCHORS, BATCH, DATA_SHA, SEED, STEPS, check_data

CHECKPOINT = "2ca365a9d91387f384c2e24949a5a3530f8dcaf14c9bc81e0e785eaf90875913"
TERMS = ("ce", "distance", "confidence", "prefix")


def shared(model):
    return [p for name, p in model.named_parameters() if not name.startswith("confidence.")]


def contribution(model, target, row, cuts, batch, accum):
    """Accumulate the batch mean. Each term has its own full backward pass."""
    if batch < 1 or not cuts or len(cuts) > ANCHORS:
        raise ValueError("Use a complete compact training turn")
    head = target.get_output_embeddings()
    if head.weight.requires_grad:
        raise ValueError("Qwen must be frozen")
    params = shared(model)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=head.weight.dtype == torch.bfloat16):
        pred, z, teacher, actual, valid = prepare_turn(model, target, row, cuts)
        gold = head(teacher)
        logits = head(pred) + model.bias_out(z)
        conf = model.confidence_logits(pred, z)
        weights = slot_weights(valid)
        sums, _ = components(logits, gold, actual, conf, weights)
        values = sums / (weights.sum() + 1e-6)
        ce, distance, bce = values.unbind()
        original, _ = loss_and_stats(pred, logits, teacher, gold, actual, valid)
        terms = (CE * ce, L1 * distance, CONFIDENCE * bce, original)
    for i, name in enumerate(TERMS):
        grads = torch.autograd.grad(terms[i] / batch, params, retain_graph=i+1 < len(TERMS),
                                    allow_unused=True)
        if name not in accum:
            accum[name] = [torch.zeros_like(p) for p in params]
        for v, g in zip(accum[name], grads):
            if g is not None:
                v.add_(g)
        del grads
    with torch.no_grad():
        top = gold.argmax(-1)
        return dict(positions=int(valid.sum()), recorded_top=int(((top == actual) & valid).sum()),
                    guessed_top=int(((top == logits.argmax(-1)) & valid).sum()),
                    overlap=float(1 - .5 * distance), **{k: float(x.detach()) for k, x in zip(TERMS, terms)})


def dot(a, b):
    return math.fsum(float(torch.dot(x.reshape(-1), y.reshape(-1))) for x, y in zip(a, b))


def summarize(accum):
    if set(accum) != set(TERMS) or len({len(gs) for gs in accum.values()}) != 1:
        raise ValueError("Incomplete gradient panel")
    groups = dict(accum)
    groups["proposal"] = [x + y for x, y in zip(groups["ce"], groups["distance"])]
    groups["all"] = [x + y for x, y in zip(groups["proposal"], groups["confidence"])]
    norms = {k: math.sqrt(dot(g, g)) for k, g in groups.items()}
    if any(not math.isfinite(n) or n == 0 for n in norms.values()):
        raise ValueError("Non-finite or empty gradient")
    def cosine(a, b):
        return dot(groups[a], groups[b]) / (norms[a] * norms[b])
    stats = {k + "_norm": n for k, n in norms.items()}
    for a, b in (("ce", "distance"), ("proposal", "confidence"), ("proposal", "prefix"),
                 ("all", "prefix"), ("ce", "prefix"), ("distance", "prefix")):
        stats[a+"_"+b+"_cos"] = cosine(a, b)
    return stats


def measure(model, target, train, order, batch):
    accum, turns = {}, []
    for cursor in range((batch-1)*BATCH, batch*BATCH):
        row = train[order[cursor]]
        cuts = sample_positions(len(row["completion_ids"]), ANCHORS, SEED, cursor, "matched")
        turns.append(contribution(model, target, row, cuts, BATCH, accum))
    counts = {k: sum(r[k] for r in turns) for k in ("positions", "recorded_top", "guessed_top")}
    means = {k: sum(r[k] for r in turns)/BATCH for k in ("overlap", *TERMS)}
    return dict(batch=batch, **counts, **means, **summarize(accum))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "checkpoint"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    if sha_file(args.checkpoint) != CHECKPOINT:
        raise ValueError("Expected the retained 32-update model")
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.root / "data/local-round1"
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sig = ck["signature"]
    if (ck["best"]["step"] != 32 or sig["mode"] != "overlap" or sig["sampler"] != "matched"
            or sig["data"] != DATA_SHA or sig["anchors"] != ANCHORS or sig["seed"] != SEED
            or sig["teacher"] != TARGET or sig["batch"] != BATCH):
        raise ValueError("Early training recipe changed")
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    records = []
    with closing(RegeneratedRows(data / "train.jsonl", split="train", revision=TARGET)) as rows, \
            closing(RegeneratedRows(data / "validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(data, rows, valid)
        order = selection(rows, STEPS*BATCH)
        if digest(order) != sig["order"]:
            raise ValueError("Changed training order")
        torch.manual_seed(SEED)
        model = OverlapDraft()
        for step in (0, 32):
            if step:
                model.load_state_dict(ck["model"])
            for batch in (33, 34):
                row = dict(step=step, **measure(model, target, rows, order, batch))
                print("GRADIENTS", row, flush=True)
                records.append(row)
    path = args.out/"gradients.csv"
    path.write_text(export(records))
    write_json(args.out/"study.json", dict(sha256=sha_file(path), target=TARGET, data=DATA_SHA,
               checkpoint=CHECKPOINT, order=sig["order"], release=os.environ["REUSE_COMMIT"]))


if __name__ == "__main__":
    main()
