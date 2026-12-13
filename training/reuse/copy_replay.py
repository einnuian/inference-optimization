"""Test retrieval as a replacement for low-ranked verifier rows on fixed prefixes."""
from __future__ import annotations

import argparse
import csv
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .compact import CompactDraft
from .copy_tree import accepted, alternatives, paths
from .decode import decode_head
from .diagnostic import groups, hit_length, read_compact
from .mtp_replay import aggregate
from .mtp_tree import propose
from .paired import export, load
from .readout import counts, frames
from .supervision import validation_cut
from .train import check_data


def score(variants, truth):
    """Reveal the answer only after the candidate sets have been finalized."""
    baseline = set(variants["original"])
    if not truth or not baseline or len(truth) > 7:
        raise ValueError("Require a nonempty draft and a recorded continuation")
    hits, changed = {}, {}
    for k, nodes in variants.items():
        if len(set(nodes)) != len(nodes) or len(nodes) != len(baseline):
            raise ValueError("Candidate count changed")
        hits[k] = accepted(nodes, truth)
        changed[k] = len(set(nodes) - baseline)
    return hits, changed


def summarize(data, trials=10000):
    summary = []
    for panel, cases in (("all", data), ("rare", [r for r in data if r["rare"]]),
                         ("frequent", [r for r in data if not r["rare"]])):
        for width in (15, 31):
            rows = [dict(group=x["group"], length=x["length"], hits=x[str(width)]["hits"]) for x in cases]
            for r in aggregate(rows, trials, control="original"):
                k = r["method"]
                changed = [x[str(width)]["changed"][k] for x in cases]
                summary.append(dict(panel=panel, width=width, replaced=sum(changed),
                                    windows_changed=sum(n > 0 for n in changed), **r))
    return summary


def validate_original(summary, baseline, model, checkpoint, features, replay):
    """Require agreement with the earlier, independent lane-based evaluator."""
    ref = read(baseline/"study.json")
    if (ref["checkpoint"] != checkpoint or ref["model"] != model or not ref["ranking"]
            or ref["features"] != features or ref["replay"] != replay
            or ref["sha256"] != sha_file(baseline/"tree.csv")
            or ref["checks"] != sha_file(baseline/"checks.json")
            or read(baseline/"checks.json") != {"first": 0, "prefix": 0, "base": 0}):
        raise ValueError("Invalid baseline receipt")
    with (baseline/"tree.csv").open() as stream:
        controls = {x["method"]: x for x in csv.DictReader(stream) if x["control"] == "full"}
    for width in (15, 31):
        prior = controls[f"best-{width}-t1"]
        current, = [x for x in summary if x["panel"] == "all" and x["width"] == width
                    and x["method"] == "original"]
        if any(current[k] != int(prior[k]) for k in ("groups", "total", "hits_1", "hits_2", "hits_3", "hits_7")):
            raise ValueError("Unmodified tree differs from the original replay")


def evaluate(train, rows, labels, folder, model, target, name):
    freq = counts(train)
    wrapper, data = CompactDraft(model, target, "fresh"), []
    for (panel, i), saved, frame in zip(groups(rows), labels, frames(folder), strict=True):
        row = rows[i]
        cut, = validation_cut(row, i)
        committed = row["prompt_ids"]+row["completion_ids"][:cut]
        if (frame["id"] != saved["id"] or digest(row["id"]) != saved["id"] or panel != saved["panel"]
                or digest(row["group_id"]) != saved["group"] or saved["cut"] != cut
                or saved["start"] != len(committed)-1 or int(frame["previous"][0]) != committed[-1]):
            raise ValueError("Different starting context")
        if panel != "additional":
            continue
        memory = model.memory(frame["memory"])
        x = frame["previous"][:1]
        hidden = model(memory, x.new_tensor([len(memory)]), wrapper.embed(x))
        base = wrapper.logits(hidden)
        grid = propose(wrapper.markov_head, base, x, "recursive")
        chain = decode_head(wrapper, base, x)[0].tolist()
        ranked = paths(grid, 31)
        proposed = {w: alternatives(ranked[:w], committed) for w in (15, 31)}
        truth = frame["greedy"]
        reference = saved["models"][name]
        if (len(truth) != saved["length"] or hit_length(chain, truth) != reference["hits"]
                or chain != grid.chain()[0].tolist()
                or hit_length(base[0].argmax(-1).tolist(), truth) != reference["base_hits"]):
            raise ValueError("Compact control changed")
        result = dict(group=saved["group"], length=len(truth), rare=freq[truth[0]] <= 32)
        for w, variants in proposed.items():
            hits, changed = score(variants, truth)
            result[str(w)] = dict(hits=hits, changed=changed)
        data.append(result)
        if len(data) % 64 == 0:
            print("COPY", len(data), flush=True)
    if len(data) != 256:
        raise ValueError("Incomplete panel")
    return data


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for arg in ("root", "features", "replay", "compact", "baseline", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    name, model, h = read_compact(args.compact)
    if name != "prefix-2304" or read(args.replay/"complete.json")["revisions"][name] != h:
        raise ValueError("Require the prefix model at step 2304")
    labels = load([args.features, args.replay])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as tr, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as rows:
        check_data(folder, tr, rows)
        cases = evaluate(tr, rows, labels, args.features, model, target, name)
    summary = summarize(cases)
    feat, replay = (sha_file(f/"complete.json") for f in (args.features, args.replay))
    validate_original(summary, args.baseline, name, h, feat, replay)
    # Store counts and digests only. Keep the prompts and token IDs in the source dataset.
    write_json(args.out/"cases.json", cases)
    (args.out/"copy.csv").write_text(export(summary))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], checkpoint=h, model=name,
               features=feat, replay=replay, baseline=sha_file(args.baseline/"study.json"),
               cases=sha_file(args.out/"cases.json"), sha256=sha_file(args.out/"copy.csv")))


if __name__ == "__main__":
    main()
