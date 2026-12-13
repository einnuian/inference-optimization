"""Read the same frozen attention as a state update and a sparse token signal."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .compact import CompactDraft
from .diagnostic import groups, read_compact
from .literal_attention import MODES, STRENGTH, measure, proposals
from .paired import export, load
from .readout import frames
from .supervision import validation_cut
from .train import check_data

NAME = "prefix-same-row-64-256"


def confirmed(row, idx, frame, label):
    cut, = validation_cut(row, idx)
    if (digest(row["id"]) != label["id"] or digest(row["group_id"]) != label["group"]
            or frame["id"] != label["id"] or cut != label["cut"]
            or len(frame["greedy"]) != label["length"]):
        raise ValueError("Unpaired validation position")
    prefix = row["prompt_ids"] + row["completion_ids"][:cut]
    if (len(prefix) != label["start"]+1 or prefix[-1] != int(frame["previous"][0])
            or any(len(tap) != min(len(prefix)-1, 32) for tap in frame["memory"])):
        raise ValueError("Misaligned history or unconfirmed anchor")
    return torch.tensor(prefix, dtype=torch.long)


def check(result, label):
    if (tuple(result) != ("original", *MODES)
            or result["original"]["chain"] != label["hits"]
            or result["original"]["base"] != label["base_hits"]):
        raise ValueError("Original Compact predictions changed or incomplete variants")
    for pos in ("current", "next"):
        uniform, learned = (result[arm+"-"+pos] for arm in ("uniform", "learned"))
        if uniform["mass"] == 0 and learned["mass"] > 0:
            raise ValueError("A learned vote addressed a token outside the permitted history")


def collect(model, target, data, labels, features):
    wrapper = CompactDraft(model, target, "fresh")
    results, seen = [], set()
    for (panel, idx), label, frame in zip(groups(data), labels, frames(features), strict=True):
        if label["panel"] != panel:
            raise ValueError("Changed validation split")
        if panel != "additional":
            continue
        if label["group"] in seen:
            raise ValueError("Use one start per additional conversation group")
        seen.add(label["group"])
        prefix = confirmed(data[idx], idx, frame, label)
        memory = model.memory(frame["memory"])
        result = {}
        for key, logits, mass in proposals(model, wrapper, memory, prefix):
            result[key] = measure(wrapper, logits, prefix[-1:], frame["greedy"], mass)
        check(result, label["models"][NAME])
        results.extend(dict(window=len(seen), length=label["length"], method=key, **row)
                       for key, row in result.items())
        if len(seen) % 64 == 0:
            print("CHECKED", len(seen), flush=True)
    if len(seen) != 256:
        raise ValueError("Require all 256 additional conversation groups")
    return results


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use the original 16 CPU threads")
    args.out.mkdir(parents=True, exist_ok=False)
    name, model, revision = read_compact(args.compact)
    if name != NAME or revision != read(args.replay/"complete.json")["revisions"][name]:
        raise ValueError("Use the 256-step same-position retrieval checkpoint")
    labels = load([args.features, args.replay])
    target = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    folder = args.root/"data/local-round1"
    with (closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train,
          closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as validation):
        check_data(folder, train, validation)
        results = collect(model, target, validation, labels, args.features)
    file = args.out/"literal.csv"
    file.write_text(export(results))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], checkpoint=revision,
               teacher=TARGET, features=sha_file(args.features/"complete.json"),
               replay=sha_file(args.replay/"complete.json"), threads=torch.get_num_threads(),
               modes=list(MODES), strength=STRENGTH, sha256=sha_file(file)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "features", "replay", "compact", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
