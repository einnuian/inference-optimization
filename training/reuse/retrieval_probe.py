"""Measure the contribution of the history read in a fixed Compact checkpoint."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read, snapshot, target_model
from .compact import CompactDraft, rms
from .continuation import RULES, weights
from .copy_tree import accepted, paths
from .decode import decode_head
from .diagnostic import compact_models, hit_length
from .mtp_tree import propose
from .paired import export, load
from .readout import frames

BASE = "prefix-256"
DENSE = "prefix-matched-512-256"
ORIGINAL = {BASE, DENSE, "prefix-spread-64-256"}
RETRIEVAL = {f"prefix-{r}-64-256" for r in RULES}
MODES = ("full", "off", "mean", "latest")


def alternatives(model, memory, anchors, embeddings):
    """Change the read at inference only. Every arm uses the same trained gate."""
    full = model(memory, anchors, embeddings)
    if getattr(model, "rule", None) not in RULES:
        return dict(full=full)
    compressed, late = memory.split([model.c.width, model.c.target], -1)
    x, bank, valid, indexes = model.mix(compressed, anchors, embeddings)
    y = model.project(x)
    gate = model.gate(x).tanh()
    q, k = rms(model.query(x)), rms(model.key(rms(bank)))
    scores = q @ k.transpose(1, 2) * (model.c.rank ** -0.5)
    allowed = weights(torch.zeros_like(scores), valid, model.rule)
    # Eligible values form a suffix. For the latest-state arm, suppress the
    # entire update if the corresponding query has no eligible value.
    last = torch.zeros_like(allowed)
    last[..., -1] = allowed[..., -1] > 0
    values = late[indexes.clamp_min(0)].masked_fill(~valid[..., None], 0)

    def predict(attention):
        return model.final(y + gate * (attention @ values))

    if not torch.equal(full, predict(weights(scores, valid, model.rule))):
        raise ValueError("Reconstructed history read changed the original projection")
    return dict(full=full, off=model.final(y), mean=predict(allowed), latest=predict(last))


def score(wrapper, anchor, hidden, truth):
    base = wrapper.logits(hidden)
    greedy = decode_head(wrapper, base, anchor)[0].tolist()
    grid = propose(wrapper.markov_head, base, anchor, "recursive")
    if grid.chain()[0].tolist() != greedy:
        raise ValueError("Changed the dense greedy chain")
    top = paths(grid, 31)
    if len(top) != 31 or len(set(top)) != 31:
        raise ValueError("Expected distinct paths")
    return dict(chain=hit_length(greedy, truth),
                base=hit_length(base[0].argmax(-1).tolist(), truth),
                tree15=accepted(top[:15], truth), tree31=accepted(top, truth))


def verify(row, reference):
    if set(row) != set(reference):
        raise ValueError("Missing or extra checkpoint")
    for name, arms in row.items():
        required = MODES if name in RETRIEVAL else ("full",)
        if set(arms) != set(required):
            raise ValueError("Incomplete set of history interventions")
        expected = reference[name]
        if (arms["full"]["chain"], arms["full"]["base"]) != (
                expected["hits"], expected["base_hits"]):
            raise ValueError("Frozen predictions changed")


def run(models, target, folder, labels):
    data = []
    for frame, label in zip(frames(folder), labels, strict=True):
        truth = frame["greedy"]
        if frame["id"] != label["id"] or len(truth) != label["length"]:
            raise ValueError("Unpaired positions")
        if label["panel"] != "additional":
            continue
        anchor = frame["previous"][:1]
        row = {}
        for name, model in models.items():
            wrapper = CompactDraft(model, target, "fresh")
            memory = model.memory(frame["memory"])
            hidden = alternatives(model, memory, anchor.new_tensor([len(memory)]), wrapper.embed(anchor))
            row[name] = {k: score(wrapper, anchor, z, truth) for k, z in hidden.items()}
        verify(row, {k: label["models"][k] for k in models})
        data.append((label["group"], len(truth), row))
        if len(data) % 32 == 0:
            print("FROZEN", len(data), flush=True)
    if len(data) != 256 or len(set(g for g, _, _ in data)) != 256:
        raise ValueError("Expected the registered separate conversation groups")
    return data


def summarize(data, trials=10000):
    """Pair each ablation with its own checkpoint. Compare full models to Compact."""
    if not data or len(set(g for g, _, _ in data)) != len(data) or trials < 100:
        raise ValueError("Expected independent groups and at least 100 resamples")
    columns = [(name, mode) for name, arms in sorted(data[0][2].items()) for mode in arms]
    lengths = np.array([n for _, n, _ in data])
    rng = np.random.default_rng(20261213)
    w = rng.multinomial(len(data), np.full(len(data), 1/len(data)), size=trials)
    records = []
    for metric in ("chain", "base", "tree15", "tree31", "first", "both"):
        key = "chain" if metric in ("first", "both") else metric
        values = np.array([[row[m][arm][key] for m, arm in columns] for _, _, row in data])
        if np.any((values < 0) | (values > lengths[:, None])):
            raise ValueError("Match length outside the recorded continuation")
        valid = lengths >= (2 if metric == "both" else 1)
        counts = w[:, valid].sum(axis=1)
        if not np.all(counts > 0):
            raise ValueError("No eligible positions for a paired comparison")
        values = values[valid]
        if metric in ("first", "both"):
            values = (values >= (2 if metric == "both" else 1)).astype(int)
        means = (w[:, valid] @ values) / counts[:, None]
        for j, (name, mode) in enumerate(columns):
            ref = (BASE, "full") if mode == "full" else (name, "full")
            i = columns.index(ref)
            diff = values[:, j]-values[:, i]
            lo, hi = np.quantile(means[:, j]-means[:, i], [.025, .975])
            records.append(dict(model=name, mode=mode, metric=metric, groups=len(values),
                                total=values[:, j].sum(), reference=ref[0], reference_total=values[:, i].sum(),
                                gain=diff.mean(), lower=lo, upper=hi, improved=(diff > 0).sum(),
                                worse=(diff < 0).sum(), samples=trials))
    return records


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for k in ("root", "features", "replay", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--compact", type=Path, nargs="+", required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    models, hashes = compact_models(args.compact)
    if set(models) != ORIGINAL | RETRIEVAL or hashes != read(args.replay/"complete.json")["revisions"]:
        raise ValueError("Use the five registered 256-update checkpoints")
    labels = load([args.features, args.replay])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    data = run(models, target, args.features, labels)
    out = args.out/"summary.csv"
    out.write_text(export(summarize(data)))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], revisions=hashes,
               features=sha_file(args.features/"complete.json"), replay=sha_file(args.replay/"complete.json"),
               groups=len(data), sha256=sha_file(out)))


if __name__ == "__main__":
    main()
