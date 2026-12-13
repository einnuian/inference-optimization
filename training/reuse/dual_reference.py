"""Score each fixed draft once against the saved and independently generated labels."""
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
from .artifacts import digest, read, snapshot, target_model
from .compact import CompactDraft, Config
from .fresh_reference import EOS
from .paired import export
from .rounding import platform
from .score_context import COUNTS, examples, panels
from .score_probe import METHODS, compare, score, summarize
from .score_readout import CachedScores
from .score_replay import load, trace
from .selection import FEATURES
from .summarize import checked_lines
from .train import check_data


REFERENCE_RELEASE = "9f4314dad4c344533066d8d8fef4619c0aa0a6cc"


def references(folder):
    receipt = read(folder/"study.json")
    if (receipt["teacher"] != TARGET or receipt["release"] != REFERENCE_RELEASE
            or receipt["original"] != FEATURES or receipt["counts"] != COUNTS
            or receipt["platform"]["threads"] != 16 or receipt["eos"] != EOS
            or sha_file(folder/"agreement.csv") != receipt["agreement"]):
        raise ValueError("Unexpected reference generation")
    rows = checked_lines(folder/"references.jsonl", receipt["references"])
    fields = ("panel", "case", "horizon")
    if (len(rows) != sum(COUNTS.values()) or export([{**{k: r[k] for k in fields}, **r["stats"]}
            for r in rows]) != (folder/"agreement.csv").read_text()):
        raise ValueError("Incomplete or changed reference report")
    return rows


def aligned(record, panel, i, prefix, frame, label, *, eos=EOS, vocab=Config().vocab):
    old, new = record["saved"], record["fresh"]
    if (record["case"] != i or label["panel"] != panel or record["panel"] != panel
            or record["prefix"] != digest(prefix.tolist()) or record["id"] != label["id"]
            or record["horizon"] != label["recorded"] or old != list(frame["greedy"])
            or any(not 1 <= len(seq) <= record["horizon"] <= 7 for seq in (old, new))
            or (len(new) < record["horizon"] and new[-1] not in eos)
            or any(type(x) is not int or not 0 <= x < vocab for x in new)
            or any(x in eos for x in new[:-1])):
        raise ValueError("Changed prefix, panel, answer or stopping rule")
    stats = record["stats"]
    match = next((j for j, (s, f) in enumerate(zip(old, new)) if s != f), min(len(old), len(new)))
    changed, margin = old != new, stats["score_margin"]
    if (changed and match == min(len(old), len(new))
            or stats["matching"] != match or stats["comparable"] != match+int(changed)
            or stats["first_difference"] != (match+1 if changed else 0)
            or (changed and (type(margin) not in (float, int) or not math.isfinite(margin) or margin < 0))
            or (not changed and margin != "")
            or stats["saved_length"] != len(old) or stats["fresh_length"] != len(new)
            or stats["all_same"] != int(old == new) or stats["first_same"] != int(old[0] == new[0])):
        raise ValueError("Incorrect agreement flags")
    return old, new


def grading(proposals, old, new):
    out = {}
    for name, reference in (("saved", old), ("fresh", new)):
        out[name+"_eligible"] = len(reference)
        out.update({name+"_"+key: value for key, value in score(proposals, reference).items()})
    return out


@torch.inference_mode()
def run(args, train, data):
    args.out.mkdir(parents=True, exist_ok=False)
    models, sha, manifest = load(args.root/"research-reuse-dec12", args.models, args.contexts)
    if trace(train) != manifest["progress"]["sampling"]:
        raise ValueError("Unexpected training samples")
    refs = iter(references(args.references))
    frames = examples(args.features, data)
    sets = panels(args.contexts, args.features, data)
    net = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    drafts = {k: CompactDraft(m, net, "fresh") for k, m in models.items()}
    cache = CachedScores(models["scores"], net.get_output_embeddings())
    results, same_label = [], []
    for panel, samples in sets.items():
        for i, (states, first, truth) in enumerate(samples, 1):
            prefix, frame, label = next(frames)
            reference = next(refs)
            if truth.tolist() != list(frame["greedy"]) or not torch.equal(first, prefix[-1:]):
                raise ValueError("Different original labels or anchor")
            offered, _ = compare(drafts, cache, states, first)
            old, new = aligned(reference, panel, i, prefix, frame, label)
            results.append(dict(panel=panel, case=i, same=int(old == new), **grading(offered, old, new)))
            same_label.append(dict(panel=panel, case=i, eligible=len(old), **score(offered, old)))
            if i % 32 == 0:
                print("BOTH", panel, i, flush=True)
    if next(refs, None) is not None or next(frames, None) is not None:
        raise ValueError("Unexpected additional cases")
    summary = summarize(same_label)
    table = args.out/"dual.csv"
    table.write_text(export(results))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET,
               source=FEATURES, models=sha, methods=list(METHODS), platform=platform(), saved=summary,
               sha256=sha_file(table), references=sha_file(args.references/"study.json"),
               contexts=sha_file(args.contexts/"contexts.json"), training=sha_file(args.models/"trained.json")))
    print("CHECKED", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "features", "contexts", "models", "references", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Expected 16 CPU threads")
    data = args.root/"data/local-round1"
    with (closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as tr,
          closing(RegeneratedRows(data/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(data, tr, valid)
        run(args, tr, valid)
