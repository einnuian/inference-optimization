"""Do training gains on a chain transfer to a wider tree at a fixed update?"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read, snapshot, target_model
from .compact import CompactDraft
from .diagnostic import compact_models
from .paired import export, load
from .readout import frames
from .retrieval_probe import score

HISTORY = ("original", "adapter", "same-row")
SHORTLIST = {
    "original": "prefix-shortlist-original-256",
    "repeat": "prefix-shortlist-repeat-256",
    "new": "prefix-shortlist-new-256",
    "earlier-64": "prefix-256",
    "earlier-512": "prefix-matched-512-256",
    "earlier-2304": "prefix-2304",
}
PANELS = {
    "shortlist": tuple(SHORTLIST),
    "gates": ("original", "token", "context"),
    "history": HISTORY,
    "coverage": ("original", "dense"),
    "density": tuple(f"{name}-{cap}" for cap in (64, 512) for name in HISTORY),
}
FIELDS = ("base", "chain", "tree15", "tree31")
BOOTSTRAP = 20261213


def checkpoints(panel):
    """Map each architecture and initial seed to the name checked by diagnostic."""
    if panel == "shortlist":
        return {(k, 42): v for k, v in SHORTLIST.items()}
    names = {}
    for family in PANELS[panel]:
        if panel == "density":
            recipe = family.replace("original", "matched")
            names[family, 42] = "prefix-256" if recipe == "matched-64" else f"prefix-{recipe}-256"
            continue
        for seed in ((42,) if panel == "gates" else (42, 43, 44)):
            body = {"original": "matched-64", "dense": "matched-512",
                    "token": "gate-token-64", "context": "gate-context-64"}.get(family, family+"-64")
            if seed != 42:
                body += f"-init{seed}"
            names[family, seed] = "prefix-256" if (family, seed) == ("original", 42) else f"prefix-{body}-256"
    return names


def compare(rows, panel, trials=10000):
    """Resample the same conversations across every seed, training arm and width."""
    names = checkpoints(panel)
    seeds = sorted({seed for _, seed in names})
    n = len(rows)
    if n < 2 or len({group for group, _, _ in rows}) != n or trials < 100:
        raise ValueError("One window per group and at least 100 draws required")
    for _, length, scores in rows:
        if set(scores) != set(names.values()) or not 1 <= length <= 7:
            raise ValueError("Unpaired model or invalid reference length")
        for r in scores.values():
            if (set(r) != set(FIELDS) or any(type(x) is not int or not 0 <= x <= length for x in r.values())
                    or r["tree31"] < r["tree15"]):
                raise ValueError("Match length exceeds window or violates nested tree widths")
    rng = np.random.default_rng(BOOTSTRAP)
    draws = rng.multinomial(n, np.full(n, 1/n), size=trials)
    estimates = {}
    for family in PANELS[panel]:
        # Shape [group, initialization]. Each draw samples whole
        # groups with all checkpoints fixed.
        values = {f: np.array([[s[names[family, seed]][f] for seed in seeds]
                               for _, _, s in rows]) for f in FIELDS}
        values["tree31-chain"] = values["tree31"]-values["chain"]
        values["tree31-tree15"] = values["tree31"]-values["tree15"]
        estimates[family] = values

    pairs = [(candidate, control) for j, candidate in enumerate(PANELS[panel])
             for control in PANELS[panel][:j]]
    if panel == "density":
        # First vary the model at fixed coverage or vary coverage at fixed model.
        # Then compare the changes within the very same conversation.
        pairs = [(a, b) for a, b in pairs if a.rsplit("-", 1)[0] == b.rsplit("-", 1)[0]
                 or a.rsplit("-", 1)[1] == b.rsplit("-", 1)[1]]
        for j, family in enumerate(HISTORY):
            high, low = (estimates[f"{family}-{cap}"] for cap in (512, 64))
            estimates[family+"-gain"] = {f: high[f]-low[f] for f in high}
            pairs.extend((family+"-gain", name+"-gain") for name in HISTORY[:j])
    results = []
    for candidate, control in pairs:
        for metric, x in estimates[candidate].items():
            y = estimates[control][metric]
            for k in [*range(len(seeds)), *([None] if len(seeds) > 1 else [])]:
                a, b = ((x.mean(axis=1), y.mean(axis=1)) if k is None else (x[:, k], y[:, k]))
                delta = a-b
                low, high = np.quantile(draws @ delta/n, [.025, .975])
                results.append(dict(method=candidate, reference=control,
                                    seed="mean" if k is None else seeds[k], metric=metric,
                                    groups=n, mean=a.mean(), reference_mean=b.mean(),
                                    difference=delta.mean(), low=low, high=high,
                                    improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                                    draws=trials))
    return results


def verify(scores, label, names):
    for name in names:
        actual, frozen = scores[name], label["models"][name]
        if (actual["base"], actual["chain"]) != (frozen["base_hits"], frozen["hits"]):
            raise ValueError("Reproduce all saved proposal outcomes before measuring a tree")


def run(models, target, folder, labels):
    wrappers = {name: CompactDraft(model, target, "fresh") for name, model in models.items()}
    data = []
    for frame, label in zip(frames(folder), labels, strict=True):
        truth = frame["greedy"]
        if frame["id"] != label["id"] or len(truth) != label["length"]:
            raise ValueError("Mismatched frozen features or labels")
        if label["panel"] != "additional":
            continue
        anchor = frame["previous"][:1]
        row = {}
        for name, model in models.items():
            wrapper = wrappers[name]
            memory = model.memory(frame["memory"])
            hidden = model(memory, anchor.new_tensor([len(memory)]), wrapper.embed(anchor))
            row[name] = score(wrapper, anchor, hidden, truth)
        verify(row, label, models)
        data.append((label["group"], len(truth), row))
        if len(data) % 32 == 0:
            print("PAIRED", len(data), flush=True)
    if len(data) != 256:
        raise ValueError("Expected all 256 additional groups")
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True, choices=tuple(PANELS))
    for key in ("root", "features", "replay", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    models, hashes = compact_models(args.compact)
    if (set(models) != set(checkpoints(args.panel).values())
            or hashes != read(args.replay/"complete.json")["revisions"]):
        raise ValueError("Require the exact matched checkpoints for this panel")
    labels = load([args.features, args.replay])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    data = run(models, target, args.features, labels)
    summary = compare(data, args.panel)
    records = [dict(window=i, length=length, model=k, **v)
               for i, (_, length, row) in enumerate(data, 1) for k, v in row.items()]
    for name, values in (("windows", records), ("comparisons", summary)):
        (args.out/(name+".csv")).write_text(export(values))
    write_json(args.out/"study.json", dict(panel=args.panel, release=os.environ["REUSE_COMMIT"],
               features=sha_file(args.features/"complete.json"), replay=sha_file(args.replay/"complete.json"),
               revisions=hashes, groups=len(data), bootstrap=BOOTSTRAP,
               windows=sha_file(args.out/"windows.csv"), comparisons=sha_file(args.out/"comparisons.csv")))


if __name__ == "__main__":
    main()
