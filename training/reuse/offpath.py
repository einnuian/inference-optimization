"""Use the previous rejected proposal only to suggest vocabulary entries.

Qwen's rejected rows are absent from a recorded serial answer. Reconstruct
them on the actual proposal. The reconstruction is a CPU measurement of
coverage and progress only. A live verifier already produced these scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .extension import scores
from .grid import PASS_SHA, transfer_rows
from .narrow import ORDER_SHA, training_ids
from .paired import export
from .pilot import load_model
from .trajectory import TRACE_SHA, progress, references
from .vocabulary import history, top16

DEPTH = 11
CAPS = (8192, 32768)
RULES = ("fixed", "verified", "longer", "rejected")


def copy_prefix(cache, end, make_cache):
    """Build an independent cache ending immediately before the first rejected token."""
    if not 1 <= end <= cache.get_seq_length():
        raise ValueError("Invalid committed length")
    new = make_cache()
    for j, item in enumerate(cache.layers):
        new.update(item.keys[:, :, :end].clone(), item.values[:, :, :end].clone(), j)
    if new.get_seq_length() != end:
        raise ValueError("Prefix copy failed")
    return new


def rejected_states(net, cache, end, rejected, *, depth=DEPTH):
    """Run the discarded inputs on a private cache ending just before the correction."""
    if depth not in (DEPTH, 15) or rejected.ndim != 1 or not 1 <= len(rejected) <= depth:
        raise ValueError("Empty or excessive discarded block for the selected drafter")
    from transformers import DynamicCache
    branch = copy_prefix(cache, end, DynamicCache)
    out = net.model(input_ids=rejected[None], past_key_values=branch, use_cache=True)
    if out.past_key_values.get_seq_length() != end+len(rejected):
        raise ValueError("Incorrect rejected branch length")
    return out.last_hidden_state[0]


def reconstruct(net, cache, end, rejected, *, choose=top16, depth=DEPTH):
    hidden = rejected_states(net, cache, end, rejected, depth=depth)
    return choose(net.get_output_embeddings()(hidden))


def candidates(core, context, known, rejected, rule):
    """Only prior Qwen scores, committed input and the training rank are visible."""
    if (rule not in RULES or known.ndim != 2 or known.shape[-1] != 16 or not len(known)
            or rejected.ndim != 2 or rejected.shape[-1] != 16 or len(rejected) > DEPTH):
        raise ValueError("Invalid prediction history")
    if rule == "fixed":
        return core
    window = 48 if rule == "longer" else 32
    parts = [core, context, known[-window:].flatten()]
    if rule == "rejected":
        parts.append(rejected.flatten())
    return torch.cat(parts).unique(sorted=True)


def chain(head, raw, anchor, keep):
    """Gather sorted IDs from dense conditional scores. A tie selects the lower ID."""
    prev = anchor.reshape(1)
    chosen = []
    for row in raw:
        score = row + head.compute_step_bias(prev, None)[0]
        prev = keep[score.index_select(0, keep).argmax()].reshape(1)
        chosen.append(prev)
    return torch.cat(chosen)


def walk(seq, prompt, prior, base, head, core, rule, rejected_logits):
    n = len(seq)-prompt-1
    if n < 1 or len(prior) != n or base.shape[:2] != (n, DEPTH):
        raise ValueError("Inconsistent reference")
    start = prompt
    extra = seq.new_empty((0,16))
    stats = Counter()
    while start < len(seq)-1:
        i = start-prompt
        context, _ = history(seq, prompt, prior, start)
        known = prior[:i+1]
        allowed = candidates(core, context, known, extra, rule)
        guesses = chain(head, base[i], seq[start], allowed)
        # Reference tokens are consulted only after the proposal has been fixed.
        remaining = seq[start+1:].tolist()
        taken = progress(guesses.tolist(), remaining)
        stats["rounds"] += 1
        stats["size"] += len(allowed)
        stats["available"] += int((allowed == remaining[0]).any())
        if rule == "rejected" and len(extra):
            control = candidates(core, context, known, extra, "verified")
            stats["novel_rows"] += len(allowed)-len(control)
            other = chain(head, base[i], seq[start], control)
            diff = taken-progress(other.tolist(), remaining)
            stats["gain"] += max(0, diff)
            stats["loss"] += max(0, -diff)
            stats["changed"] += int(not torch.equal(guesses, other))
            stats["added_next"] += int((extra == remaining[0]).any() and not (control == remaining[0]).any())
        start += taken
        extra = seq.new_empty((0,16))
        if rule == "rejected" and taken <= DEPTH and start < len(seq)-1:
            # The current anchor (the correction) has not been consumed. Pick
            # up at the rejected input with the same absolute position.
            bad = guesses[taken-1:]
            if bad[0] == seq[start]:
                raise ValueError("The proposal had no mismatch at the fork")
            extra = rejected_logits(start, bad)
            if extra.shape != (len(bad),16):
                raise ValueError("Missing scores from the discarded proposal")
            stats["forks"] += 1
    return dict(starts=n, **{k:stats[k] for k in ("rounds", "size", "available", "forks", "novel_rows",
                                                  "changed", "added_next", "gain", "loss")})


def compare(net, dspark, order, prompt, answer):
    seq = torch.tensor(prompt+answer)
    anchors = torch.arange(len(prompt), len(seq)-1)
    out = net.model(input_ids=seq[None], use_cache=True, output_hidden_states=True)
    cache = out.past_key_values
    prior = top16(net.get_output_embeddings()(out.last_hidden_state[0, anchors-1]))
    features = torch.cat([out.hidden_states[i+1] for i in dspark.target_layer_ids], -1)
    raw = scores(dspark, features, seq[None], anchors, DEPTH, "stair")
    del out, features
    def rejected_logits(start, bad):
        return reconstruct(net, cache, start, bad)
    for k in CAPS:
        core = order[:k].sort().values
        for rule in RULES:
            row = walk(seq, len(prompt), prior, raw, dspark.markov_head, core, rule, rejected_logits)
            yield dict(depth=DEPTH, k=k, method=rule, **row)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--transfer", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    order = training_ids(args.root)
    path = snapshot(args.root)
    model_path, revision = resolve(args.root, "dspark")
    net = target_model(path, device="cpu", disable_mmap=True)
    draft = load_model(model_path, "dspark", device="cpu", disable_mmap=True)
    cases = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    records = []
    for i, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
        items = list(compare(net, draft, order, prompt, answer))
        records.extend(dict(prompt=i, **r) for r in items)
        print("DONE", i, [r["rounds"] for r in items], flush=True)
    if len(records) != (20 if args.transfer else 10)*len(CAPS)*len(RULES):
        raise ValueError("Incomplete panel")
    file = args.out/"offpath.csv"
    file.write_text(export(records))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspark=revision, panel=PANEL_SHA, order=ORDER_SHA,
               reference=PASS_SHA if args.transfer else TRACE_SHA, sha256=sha_file(file)))


if __name__ == "__main__":
    main()
