"""Localize compact-drafter first-token errors on the additional conversations.

Teacher projections here use the true next hidden state. They diagnose a
linear subspace and cannot generate tokens at inference time.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from .artifacts import digest, read, snapshot, target_model
from .diagnostic import groups, read_compact
from .paired import export, load
from .supervision import selection, validation_cut
from .train import ANCHORS, BATCH, SEED, STEPS, check_data


def basis(weight, scale):
    """RMSNorm's scalar denominator preserves the span. Include its learned scale."""
    if weight.ndim != 2 or weight.size(0) < weight.size(1) or scale.shape != (weight.size(0),):
        raise ValueError("Invalid bottleneck")
    q, r = torch.linalg.qr(scale.float()[:, None]*weight.float(), mode="reduced")
    if r.diagonal().abs().min() < 1e-6 or not torch.isfinite(q).all():
        raise ValueError("Invalid or rank-deficient subspace")
    return q


def project(h, q):
    z = h.float() @ q
    retained = z.square().sum(-1)/h.float().square().sum(-1)
    if not torch.isfinite(retained).all() or (retained > 1.0001).any():
        raise ValueError("Invalid projection energy")
    return z @ q.T, retained


def lookup(prefix, limit=8):
    """Copy the first successor of the longest prior suffix, breaking ties by recency."""
    for n in range(min(limit, len(prefix)-1), 0, -1):
        suffix = prefix[-n:]
        for i in range(len(prefix)-1, n-1, -1):
            if prefix[i-n:i] == suffix:
                return n, prefix[i]
    return 0, None


def categories(history, answer, confidence, freq, window):
    if answer in history[-window-1:]:
        recency = "recent"
    elif answer in history:
        recency = "earlier"
    else:
        recency = "absent"
    return ("all", recency, "confident" if confidence >= .9 else "uncertain",
            "rare" if freq[answer] <= 32 else "frequent")


def counts(train):
    c = Counter()
    for cursor, i in enumerate(selection(train, BATCH*STEPS)):
        x = train[i]["completion_ids"]
        c.update(x[j] for j in sample_cuts(len(x), ANCHORS, SEED, cursor))
    return c


def summarize(data, minimum=20):
    result = []
    for group, rows in sorted(data.items()):
        if len(rows) < minimum:
            continue
        result.append(dict(group=group, observations=len(rows),
                           **{k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}))
    return result


def frames(folder):
    receipt = read(folder/"complete.json")
    for key, h in sorted(receipt["features"].items()):
        if Path(key).name != key or sha_file(folder/key) != h:
            raise ValueError("Changed validation states")
        yield from torch.load(folder/key, weights_only=True, map_location="cpu")


def inspect(train, rows, model, target, args, name):
    q = basis(model.project.weight, model.final.weight)
    g = torch.Generator().manual_seed(125)
    control = basis(torch.randn(q.shape, generator=g), torch.ones(len(q)))
    logits = target.get_output_embeddings()
    embed = target.get_input_embeddings()
    freq = counts(train)
    labels = load([args.features, args.replay])
    cases = groups(rows)
    reader = frames(args.features)
    data = defaultdict(list)
    if len(labels) != len(cases):
        raise ValueError("Incomplete validation panel")
    for (panel, idx), label in zip(cases, labels):
        frame = next(reader)
        row = rows[idx]
        cut, = validation_cut(row, idx)
        if (digest(row["id"]) != label["id"] or frame["id"] != label["id"] or
                panel != label["panel"] or cut != label["cut"] or
                digest(row["group_id"]) != label["group"]):
            raise ValueError("Changed sample")
        if panel != "additional":
            continue
        history = row["prompt_ids"]+row["completion_ids"][:cut]
        answer = frame["greedy"][0]
        saved = label["models"][name]
        if int(frame["previous"][0]) != history[-1]:
            raise ValueError("Misaligned preceding token")
        memory = model.memory(frame["memory"])
        x = frame["previous"][:1]
        hidden = model(memory, x.new_tensor([len(memory)]), embed(x))
        base = logits(hidden)[0, 0]
        delta = model.correction(embed(x))[0]
        if (bool(saved["base_hits"]) != (int(base.argmax()) == answer)
                or bool(saved["hits"]) != (int((base+delta).argmax()) == answer)):
            raise ValueError("Compact predictions differ from the replay")
        h = frame["hidden"][:1].float()
        best, energy = project(h, q)
        random_view, _ = project(h, control)
        teacher = logits(torch.cat([h, best, random_view]).to(hidden.dtype))
        depth, token = lookup(history)
        terms = dict(first=int(saved["hits"] > 0), consecutive=saved["hits"],
                     dspark=int(label["models"]["dspark"]["hits"] > 0),
                     base=int(saved["base_hits"] > 0), helpful=int(not saved["base_hits"] and saved["hits"] > 0),
                     harmful=int(saved["base_hits"] > 0 and not saved["hits"]),
                     rank16=int(saved["first_rank"] <= 16), kl=saved["kl"][0],
                     projected=int(int(teacher[1].argmax()) == answer),
                     random_projection=int(int(teacher[2].argmax()) == answer),
                     teacher_repeat=int(int(teacher[0].argmax()) == answer),
                     retained=float(energy[0]), cosine=float(F.cosine_similarity(hidden[0, :1].float(), h)[0]),
                     lookup_hit=int(token == answer),
                     lookup_rescue=int(token == answer and not saved["hits"]),
                     repeated_pair=int(depth >= 2), confidence=label["first_prob"])
        for key in categories(history, answer, label["first_prob"], freq, model.c.window):
            data[key].append(terms)
        if len(data["all"]) % 64 == 0:
            print("Readout checks", len(data["all"]), flush=True)
    if next(reader, None) is not None or len(data["all"]) != 256:
        raise ValueError("Changed held-out group count")
    return summarize(data)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for arg in ("root", "features", "replay", "compact", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    name, model, h = read_compact(args.compact)
    if name != "prefix-2304" or read(args.replay/"complete.json")["revisions"][name] != h:
        raise ValueError("Require the verified prefix model at step 2304")
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as tr, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as rows:
        check_data(folder, tr, rows)
        result = inspect(tr, rows, model, target, args, name)
    file = args.out/"readout.csv"
    file.write_text(export(result))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], checkpoint=h,
               replay=sha_file(args.replay/"complete.json"), teacher=TARGET, sha256=sha_file(file)))


if __name__ == "__main__":
    main()
