"""Run the same small-data learning test with DSpark supervision on a CPU node."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import platform
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .memorize import make_batches, run_arm, windows
from .paired import export
from .train import check_data, DATA_SHA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    path = snapshot(args.root)
    target = target_model(path, device="cpu", disable_mmap=True)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as rows, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as valid:
        check_data(folder, rows, valid)
        order = windows(rows)
        print("BUILD", digest(order), flush=True)
        batches = make_batches(target, rows, order, set(read(path/"generation_config.json")["eos_token_id"]))
    clean, stored = batches["fit"], batches["stored"]
    changed = ((clean.previous != stored.previous) & clean.valid).any(1)
    print("HISTORIES", int(changed.sum()), len(changed), time.perf_counter()-start, flush=True)
    records, initial, times = [], None, {}
    for mode, source in (("overlap", "stored"), ("prefix", "stored"),
                         ("overlap", "fit"), ("prefix", "fit")):
        begin = time.perf_counter()
        arm = run_arm(target, batches, mode, source)
        baseline = [{k:v for k,v in r.items() if k not in ("loss", "mode", "training")}
                    for r in arm if r["step"] == 0]
        if initial is not None and baseline != initial:
            raise RuntimeError("Initial greedy predictions differ")
        initial = baseline
        records.extend(arm)
        times[f"{mode}-{source}"] = time.perf_counter()-begin
        output = args.out/"fit.csv"
        output.write_text(export(records))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"],
               host=platform.node(), target=TARGET, data=DATA_SHA, order=digest(order),
               anchors=len(changed), changed=int(changed.sum()), torch=str(torch.__version__),
               threads=torch.get_num_threads(), seconds=times, sha256=sha_file(output)))


if __name__ == "__main__":
    main()
