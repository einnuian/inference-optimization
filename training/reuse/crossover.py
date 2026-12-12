"""Use both completed continuations as controls for direct training exposure.

Every eligible pair reverses which checkpoint saw which answer. Both arms
start from the identical update-1947 optimizer snapshot. The matched source
and length also give both histories exactly the same sampled positions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import random

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from .alignment import ExtraRows
from .artifacts import digest, read, snapshot, target_model
from .diagnostic import WIDTH, compact_models, compact_score, repair_teacher
from .extra import START, Substitution
from .paired import export
from .pilot import append
from .supervision import selection
from .train import ANCHORS, BATCH, SEED, STEPS, check_data

PRIMARY, REPLACED = "prefix-2304", "extra-2304"


def offsets(length, cursor):
    """Pick a directly trained draw and a second label-disjoint window."""
    cuts = sample_cuts(length, ANCHORS, SEED, cursor)
    direct = next((i for i in cuts if i+WIDTH <= length and
                   all(i == j or abs(i-j) >= WIDTH for j in cuts)), None)
    if direct is None:
        return None
    candidates = [i for i in range(length-WIDTH+1) if all(abs(i-j) >= WIDTH for j in cuts)]
    if not candidates:
        return None
    return direct, random.Random(17807+cursor).choice(candidates)


def choose(train, order, swapped, limit=256):
    if (len(set(order)) != len(order) or not set(swapped) <= set(order)
            or len(set(swapped.values())) != len(swapped)):
        raise ValueError("Unrecognized substitution index")
    frequency = Counter(train[i]["group_id"] for i in order)
    pairs = []
    for cursor, i in enumerate(order):
        if i not in swapped:
            continue
        row = train[i]
        if frequency[row["group_id"]] != 1:
            continue
        cuts = offsets(len(row["completion_ids"]), cursor)
        if cuts is not None:
            pairs.append((cursor, i, swapped[i], *cuts))
    take = min(len(pairs), limit)
    return random.Random(94011).sample(pairs, take), len(pairs)


def scores_at(target, models, row, direct, other, eos):
    """Process later positions first. Cropping preserves the earlier history."""
    prefix, reply = row["prompt_ids"], row["completion_ids"]
    if (abs(direct-other) < WIDTH or min(direct, other) < 0 or not prefix
            or max(direct, other)+WIDTH > len(reply)):
        raise ValueError("Require two separate, complete windows")
    last = max(direct, other)+WIDTH-1
    ids = torch.tensor([prefix + reply[:last]])
    y = target.model(input_ids=ids, output_hidden_states=True, use_cache=True)
    config = models[PRIMARY].c
    output = {}
    for cut in sorted([direct, other], reverse=True):
        start = len(prefix)+cut-1
        hidden = y.last_hidden_state[0, start:start+WIDTH]
        teacher = target.get_output_embeddings()(hidden)
        gold = teacher.argmax(-1).tolist()
        recorded = reply[cut:cut+WIDTH]
        truth = repair_teacher(target, y, start, recorded, gold, eos)
        features = [y.hidden_states[j+1][0, max(0, start-config.window):start] for j in config.taps]
        frame = dict(memory=features, previous=ids[0, start:start+WIDTH], hidden=hidden, greedy=truth)
        values = {}
        for k, model in models.items():
            s = compact_score(model, target, frame, teacher)
            values[k] = dict(consecutive=s["hits"], first=int(s["hits"] > 0),
                             both=int(s["hits"] >= 2), kl=s["kl"][0])
        output["direct" if cut == direct else "other"] = dict(n=len(truth), **values)
    return output


def summarize(records, draws=5000):
    if len(records) < 2 or draws < 100 or len({v["pair"] for v in records}) != len(records):
        raise ValueError("Need distinct matched pairs")
    output = []
    for metric in ("first", "both", "consecutive", "kl"):
        def eligible(rec):
            return all(rec[src][key]["n"] >= (2 if metric == "both" else 1)
                       for key in ("direct", "other") for src in ("original", "public"))
        subset = [row for row in records if eligible(row)]
        n = len(subset)
        if n < 2:
            raise ValueError("Insufficient eligible pairs")
        rng = np.random.default_rng(73)
        samples = rng.multinomial(n, np.full(n, 1/n), size=draws)
        def interval(z):
            estimates = (samples * z[None, :]).sum(1) / n
            lo, hi = np.quantile(estimates, [.025, .975])
            return dict(change=float(z.mean()), low=float(lo), high=float(hi), draws=draws)
        def values(src, key, model):
            a = np.array([r[src][key][model][metric] for r in subset], dtype=float)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite score")
            return a
        sources = {}
        for key in ("direct", "other"):
            a = values("original", key, PRIMARY)
            b = values("original", key, REPLACED)
            c = values("public", key, REPLACED)
            d = values("public", key, PRIMARY)
            sources[key] = (a-b+c-d)*.5
            output.append(dict(metric=metric, position=key, pairs=n, original_seen=float(a.mean()),
                               original_unseen=float(b.mean()), public_seen=float(c.mean()),
                               public_unseen=float(d.mean()), **interval(sources[key])))
        output.append(dict(metric=metric, position="interaction", pairs=n, original_seen="",
                           original_unseen="", public_seen="", public_unseen="",
                           **interval(sources["direct"]-sources["other"])))
    return output


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "pool", "prefix", "extra", "replay"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as val:
        check_data(folder, train, val)
        order = selection(train, BATCH*STEPS)
        with closing(ExtraRows(args.pool, train.groups | val.groups)) as pool:
            view = Substitution(train, pool, order, START*BATCH)
            if view.provenance != read(args.extra/"experiment.json"):
                raise ValueError("Mismatched training intervention")
            tasks, eligible = choose(train, order, view.swap)
            print("Eligible", eligible, "selected", len(tasks), flush=True)
            if len(tasks) < 80:
                raise ValueError("Too few independent pairs for the planned comparison")
            models, revisions = compact_models([args.prefix/"last.pt", args.extra/"last.pt"])
            m = read(args.replay/"complete.json")["revisions"]
            if (list(models) != [PRIMARY, REPLACED] or any(m[k] != h for k, h in revisions.items())
                    or any(read(folder/"trained.json")["signature"]["order"] != digest(order)
                           for folder in (args.prefix, args.extra))):
                raise ValueError("Changed optimizer or example order")
            path = snapshot(args.root)
            eos = set(read(path/"generation_config.json")["eos_token_id"])
            target = target_model(path, device="cpu", disable_mmap=True)
            records = []
            with (args.out/"scores.jsonl").open("x") as stream:
                for j, (cursor, left, right, direct, other) in enumerate(tasks, 1):
                    a, b = train[left], pool[right]
                    if a["source"] != b["source"] or len(a["completion_ids"]) != len(b["completion_ids"]):
                        raise ValueError("Pair no longer matches")
                    record = dict(pair=j, original=scores_at(target, models, a, direct, other, eos),
                                  public=scores_at(target, models, b, direct, other, eos))
                    append(stream, record)
                    records.append(record)
                    if j == 1 or j%16 == 0:
                        print("Paired answers", j, flush=True)
            f = args.out/"crossover.csv"
            f.write_text(export(summarize(records)))
            write_json(args.out/"study.json", dict(eligible=eligible, pairs=len(tasks), plan=digest(tasks),
                       source=view.provenance, revisions=revisions, release=os.environ["REUSE_COMMIT"],
                       inputs=sha_file(args.out/"scores.jsonl"), sha256=sha_file(f)))


if __name__ == "__main__":
    main()
