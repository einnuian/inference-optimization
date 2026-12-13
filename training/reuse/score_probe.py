"""Replay matched histories, separating model changes from BF16 score reuse."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import snapshot, target_model
from .compact import CompactDraft
from .copy_tree import accepted, paths
from .decode import decode_head
from .diagnostic import hit_length
from .mtp_tree import propose
from .paired import export
from .rounding import platform
from .score_context import COUNTS, panels
from .score_readout import CachedScores
from .score_replay import ARMS, BASES, MODELS, load, trace
from .train import check_data

METHODS = (*MODELS, "cached")
WIDTHS = (15, 31)
METRICS = ("chain", "tree15", "tree31")
POSSIBLE = {"selection": 887, "additional": 1766}


def predict(draft, logits, first):
    chain = decode_head(draft, logits, first)
    grid = propose(draft.markov_head, logits, first, "recursive")
    if not torch.equal(chain, grid.chain()):
        raise ValueError("Tree changed greedy transitions")
    trees = [paths(grid, k) for k in WIDTHS]
    if any(len(set(t)) != k or len(t) != k for t, k in zip(trees, WIDTHS, strict=True)):
        raise ValueError("Wrong number of unique proposed paths")
    return chain[0].tolist(), *trees


def compare(drafts, cached, features, first):
    """Propose every path without passing the reference to any method."""
    if tuple(drafts) != MODELS or cached.model is not drafts["scores"].model:
        raise ValueError("Expected the same checkpoint for dense and cached projections")
    proposals = {}
    for name, draft in drafts.items():
        model = draft.model
        memory = model.memory(features[:-1] if name in BASES else features)
        length, emb = first.new_tensor([len(memory)]), draft.embed(first)
        logits = draft.head(model(memory, length, emb))
        proposals[name] = predict(draft, logits, first)
        if name == "scores":
            cached.start(features[-1])
            other = cached.inputs(memory, length, emb)
            diff = (logits.float()-other.float()).abs()
            if not torch.isfinite(diff).all():
                raise ValueError("Nonfinite readout drift")
            proposals["cached"] = predict(draft, other, first)
    direct, reuse = proposals["scores"], proposals["cached"]
    stats = dict(first_same=int(direct[0][0] == reuse[0][0]),
                 chain_same=int(direct[0] == reuse[0]),
                 slots_same=sum(a == b for a, b in zip(direct[0], reuse[0], strict=True)),
                 shared15=len(set(direct[1]) & set(reuse[1])),
                 shared31=len(set(direct[2]) & set(reuse[2])),
                 max_error=float(diff.max()), mean_error=float(diff.mean()))
    return proposals, stats


def score(proposals, gold):
    if set(proposals) != set(METHODS) or not 1 <= len(gold) <= 7:
        raise ValueError("Incomplete comparison")
    row = {}
    for key in METHODS:
        chain, small, large = proposals[key]
        row[key+"_chain"] = hit_length(chain, gold)
        row[key+"_tree15"] = accepted(small, gold)
        row[key+"_tree31"] = accepted(large, gold)
    return row


def summarize(rows):
    totals = {}
    for panel, count in COUNTS.items():
        current = [r for r in rows if r["panel"] == panel]
        keys = [name+"_"+metric for name in METHODS for metric in METRICS]
        if ([r["case"] for r in current] != list(range(1, count+1))
                or sum(r["eligible"] for r in current) != POSSIBLE[panel]
                or any(not 1 <= r["eligible"] <= 7 or
                       any(not 0 <= r[k] <= r["eligible"] for k in keys) for r in current)):
            raise ValueError("Incomplete panel or impossible prefix count")
        totals[panel] = {k: sum(r[k] for r in current) for k in keys}
    if len(rows) != sum(COUNTS.values()):
        raise ValueError("Unexpected extra prefix")
    return totals


@torch.inference_mode()
def run(args, train, valid):
    args.out.mkdir(parents=True, exist_ok=False)
    models, hashes, manifest = load(args.root/"research-reuse-dec12", args.models, args.contexts)
    if trace(train) != manifest["progress"]["sampling"]:
        raise ValueError("Training windows differ from the deterministic sampler")
    contexts = panels(args.contexts, args.features, valid)
    teacher = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    drafts = {k: CompactDraft(m, teacher, "fresh") for k, m in models.items()}
    cache = CachedScores(models["scores"], teacher.get_output_embeddings())
    rows = []
    for panel, samples in contexts.items():
        for i, (features, first, gold) in enumerate(samples, 1):
            proposals, drift = compare(drafts, cache, features, first)
            row = dict(panel=panel, case=i, eligible=len(gold))
            rows.append({**row, **score(proposals, gold.tolist()), **drift})
            if i % 32 == 0:
                print("REPLAY", panel, i, flush=True)
    totals = summarize(rows)
    original = manifest["progress"]["curve"]["256"]
    repeat = {k: totals["selection"][k+"_chain"]-original[k]["matched"] for k in ARMS}
    file = args.out/"paired.csv"
    file.write_text(export(rows))
    receipt = dict(totals=totals, difference_from_training=repeat, platform=platform(),
                   models=hashes, inputs=sha_file(args.features/"complete.json"),
                   verified=sha_file(args.contexts/"contexts.json"), release=os.environ["REUSE_COMMIT"],
                   training=sha_file(args.models/"trained.json"), sha256=sha_file(file),
                   folded_bytes=cache.nbytes, cache_bytes=cache.cache_bytes)
    write_json(args.out/"study.json", receipt)
    print("PREFIXES", totals, "SELECTION DRIFT", repeat, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("root", "features", "contexts", "models", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    args = p.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Use the same thread count as in CPU training")
    folder = args.root/"data/local-round1"
    with (closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as tr,
          closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(folder, tr, valid)
        run(args, tr, valid)
