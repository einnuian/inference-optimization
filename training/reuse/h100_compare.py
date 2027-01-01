"""Compare the two Compact training runs on identical streamed Qwen continuations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..candidate_retention import write_json
from . import h100_context as ctx
from .artifacts import device_info, digest, snapshot, target_model
from .diagnostic import hit_length, read_compact
from .h100_candidate import load_candidate
from .h100_state import STEPS
from .compact import CompactDraft
from .copy_tree import accepted
from .decode import decode_head
from .history_benchmark import explicit
from .mtp_tree import MarkovTree
from .matched_eval import _window
from .verified_arms import location


def interval(sample):
    """Resample equally weighted family-level paired differences."""
    values = np.asarray(sample, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Require at least two families for a paired interval")
    rng = np.random.default_rng(20261231)
    means = rng.choice(values, (10_000, len(values))).mean(1)
    return dict(families=len(values), mean=float(values.mean()),
                interval95=np.quantile(means, [.025, .975]).tolist())


def by_family(observations):
    grouped = defaultdict(list)
    for entry in observations:
        hits = [entry[k] for k in ("old", "new")]
        if not all(type(n) is int and 0 <= n <= entry["possible"] <= ctx.WIDTH for n in hits):
            raise ValueError("Invalid consecutive match counts")
        grouped[entry["family"]].append(hits)
    return {k: np.asarray(v).mean(0) for k, v in grouped.items()}


def estimate(observations):
    families = by_family(observations)
    diff = [new - old for old, new in families.values()]
    first = by_family([dict(x, old=int(x["old"] > 0), new=int(x["new"] > 0))
                       for x in observations])
    return dict(turns=len(observations), old_new_mean=np.stack(list(families.values())).mean(0).tolist(),
                gain=interval(diff), first_gain=interval([new-old for old, new in first.values()]),
                early_stops=sum(x["possible"] < ctx.WIDTH for x in observations))


def summarize(observations):
    if digest([x["case"] for x in observations]) != ctx.IDENTITY:
        raise ValueError("Cases differ from the fixed panel")
    data = [dict(item["case"], **{k: item[k] for k in ("old", "new", "possible")})
            for item in observations]
    buckets = {n: [x for x in data if x["bucket"] == n] for n in ctx.LIMITS}
    chat = {n: by_family([x for x in buckets[n] if x["source"] == ctx.CHAT])
            for n in (4096, 8192)}
    paired = sorted(set(chat[8192]) & set(chat[4096]))
    if len(paired) != 16:
        raise ValueError("The two UltraChat length groups must share 16 families")
    # Compare the gain from retraining, within each family, across length strata.
    delta = [chat[8192][k] - chat[4096][k] for k in paired]
    trees = [dict(item["case"], old=item["old_tree"], new=item["new_tree"], possible=item["possible"])
             for item in observations]
    tree_gain = by_family(trees)
    interaction = []
    for family, chain in by_family(data).items():
        old_extra, new_extra = tree_gain[family] - chain
        interaction.append(new_extra - old_extra)
    return dict(primary=estimate(data), tree31=estimate(trees), tree_minus_chain_gain=interval(interaction),
                lengths={str(k): estimate(v) for k, v in buckets.items()},
                chat_long_minus_short_gain=interval([new - old for old, new in delta]))


def candidates(model, teacher, pre, anchor):
    """Generate the seven-slot chain and a fixed 31-node tree before accessing the reference."""
    draft = CompactDraft(model, teacher, "fresh")
    features = [pre.hidden_states[i+1][0, -model.c.window:] for i in model.c.taps]
    memory = model.memory(features)
    hidden = model(memory, anchor.new_tensor([len(memory)]), draft.embed(anchor))
    base = draft.logits(hidden)
    if not torch.isfinite(base).all():
        raise ArithmeticError("Nonfinite Compact logits")
    chain = decode_head(draft, base, anchor)
    rule = MarkovTree("best", 31)
    tokens = rule.select(draft.markov_head, base, anchor)
    if (tokens.shape != (1, 31) or not torch.equal(rule.grid.chain(), chain)
            or not torch.isfinite(rule.grid.scores).all()):
        raise ValueError("Invalid tree scores or changed greedy predecessor path")
    return chain[0], explicit(tokens, rule.tree)


@torch.inference_mode()
def compare(old, new, teacher, items, window=_window):
    """Each pair sees the very same prefill tensors, anchor and target tokens."""
    observations = []
    for case, prefix in items:
        if digest(prefix) != case["prefix"] or len(prefix) != case["size"]:
            raise ValueError("Development prefix changed")
        future = []

        def both(model, teacher, pre, anchor):
            baseline, old_tree = candidates(model, teacher, pre, anchor.clone())
            current, new_tree = candidates(new, teacher, pre, anchor.clone())
            future.append((current, old_tree, new_tree))
            return baseline

        previous, truth = window(old, teacher, prefix, ctx.WIDTH, both)
        (current, old_tree, new_tree), = future
        if (current.shape != previous.shape or current.dtype != previous.dtype
                or current.device != previous.device or current.shape != (ctx.WIDTH,)
                or not ((0 <= current) & (current < new.c.vocab)).all()
                or not 1 <= len(truth) <= ctx.WIDTH):
            raise ValueError("Invalid predictions or target continuation")
        observations.append(dict(case=case, old=hit_length(previous.tolist(), truth),
                                 new=hit_length(current.tolist(), truth), possible=len(truth),
                                 old_tree=accepted(old_tree, truth), new_tree=accepted(new_tree, truth),
                                 truth=digest(truth), predictions=digest([previous.tolist(), current.tolist(),
                                                                        old_tree, new_tree])))
    return observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "match", "run", "branch", "states", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--gpu", choices=("A6000", "L40", "L40S"), required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Require a new evaluation directory")
    info = device_info(args.gpu)
    items, panel = ctx.panel(args.root, args.branch, args.states)
    path, label, sha = location(SimpleNamespace(root=args.root, match=args.match), "matched-4608")
    name, old, actual = read_compact(path)
    new, details = load_candidate(args.run, STEPS)
    if (label, sha) != (name, actual) or old.c != new.c:
        raise ValueError("Expected same-architecture Compact weights")
    teacher = target_model(snapshot(args.root))
    observations = compare(old.cuda(), new.cuda(), teacher, items)
    summary = summarize(observations)
    report = dict(hardware=info, old=sha, new=details, panel=panel, analysis=summary,
                  observations_sha256=digest(observations))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "pairs.json", observations)
    write_json(args.out / "comparison.json", report)
    print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
