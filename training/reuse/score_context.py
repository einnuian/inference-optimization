"""Recompute the three original Qwen taps and final states on confirmed history."""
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
from .compact import Config
from .diagnostic import groups
from .literal_probe import confirmed
from .paired import load
from .readout import frames
from .selection import FEATURES
from .train import atomic_save, check_data

COUNTS = {"selection": 128, "additional": 256}


def extract(output, config):
    return [output.hidden_states[i+1][0] for i in config.taps] + [output.last_hidden_state[0]]


@torch.inference_mode()
def context(teacher, prefix, config=Config()):
    """No anchor state or later hidden state enters the drafter's history."""
    if prefix.ndim != 1 or len(prefix) < 2:
        raise ValueError("Expected a nonempty prior history followed by its anchor")
    y = teacher.model(input_ids=prefix[None, :-1], use_cache=False, output_hidden_states=True)
    return [h[-config.window:].clone() for h in extract(y, config)]


def examples(folder, data):
    if sha_file(folder/"complete.json") != FEATURES:
        raise ValueError("Unregistered frozen validation panel")
    for (panel, i), frame, label in zip(groups(data), frames(folder), load([folder]), strict=True):
        if label["panel"] != panel:
            raise ValueError("Changed purpose of a validation window")
        prefix = confirmed(data[i], i, frame, label)
        yield prefix, frame, label


def check(rows, labels, cfg=Config()):
    if len(rows) != len(labels):
        raise ValueError("Wrong number of contexts")
    for row, label in zip(rows, labels, strict=True):
        hs = row["states"]
        if (row["id"] != label["id"] or row["panel"] != label["panel"]
                or row["start"] != label["start"] or len(hs) != len(cfg.taps)+1
                or len(row["same"]) != len(cfg.taps) or any(type(x) is not bool for x in row["same"])
                or any(t.shape != (min(cfg.window, row["start"]), cfg.target)
                       or t.dtype != torch.bfloat16 or not torch.isfinite(t).all() for t in hs)):
            raise ValueError("Unpaired position, missing layer or invalid value")


def panels(folder, source, data, *, selection_only=False):
    """Use the original Qwen labels in both comparisons, including altered arithmetic."""
    receipt = read(folder/"contexts.json")
    if (receipt["teacher"] != TARGET or receipt["original"] != FEATURES
            or receipt["threads"] != 16 or set(receipt["files"]) != set(COUNTS)):
        raise ValueError("Unknown context collection")
    output = {}
    samples = examples(source, data)
    for panel, n in COUNTS.items():
        file = folder/(panel+".pt")
        if sha_file(file) != receipt["files"][panel]:
            raise ValueError("Modified context vectors")
        rows = torch.load(file, map_location="cpu", weights_only=True)
        pairs = [next(samples) for _ in range(n)]
        check(rows, [label for _, _, label in pairs])
        result = []
        for row, (prefix, frame, label) in zip(rows, pairs, strict=True):
            if (row["prefix"] != digest(prefix.tolist()) or label["panel"] != panel
                    or row["same"] != [torch.equal(u, v) for u, v in
                                       zip(row["states"][:-1], frame["memory"], strict=True)]):
                raise ValueError("Changed confirmed history or comparison to original taps")
            result.append((row["states"], prefix[-1:].clone(), torch.tensor(frame["greedy"])))
        output[panel] = result
        if selection_only:
            return output
    if next(samples, None) is not None:
        raise ValueError("Too many contexts")
    return output


def run(args, data):
    args.out.mkdir(parents=True, exist_ok=False)
    teacher = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    rows, files, counts = [], {}, {}
    for prefix, frame, label in examples(args.features, data):
        panel = label["panel"]
        hs = context(teacher, prefix)
        row = dict(panel=panel, id=label["id"], prefix=digest(prefix.tolist()), start=label["start"],
                   same=[torch.equal(u, v) for u, v in zip(hs[:-1], frame["memory"], strict=True)],
                   states=hs)
        check([row], [label])
        rows.append(row)
        if len(rows) % 16 == 0:
            print("PREFIX", panel, len(rows), flush=True)
        if len(rows) == COUNTS[panel]:
            file = args.out/(panel+".pt")
            atomic_save(file, rows)
            files[panel] = sha_file(file)
            counts[panel] = [sum(s) for s in zip(*(r["same"] for r in rows), strict=True)]
            rows = []
    if rows or set(files) != set(COUNTS):
        raise ValueError("Incomplete history")
    receipt = dict(files=files, same=counts, original=FEATURES, teacher=TARGET,
                   release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__),
                   threads=torch.get_num_threads())
    write_json(args.out/"contexts.json", receipt)
    print("PAIRED", receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "out", "features"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Expected 16 CPU threads")
    folder = args.root/"data/local-round1"
    with (closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as tr,
          closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(folder, tr, valid)
        run(args, valid)
