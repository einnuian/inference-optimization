"""Emit one de-identified timing row per request from a single verified allocation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys

from .summarize import checked_lines, drift, parse, read, summarize


def metrics(arms):
    """Identify prompts by panel index only. Never export prompt text or token IDs."""
    ref = arms["target/serial"]
    native = arms.get("target/hf", ref)
    block = arms.get("target/block-control")
    indices = {p: i+1 for i, p in enumerate(dict.fromkeys(p for p, _ in ref))}
    for method, values in sorted(arms.items()):
        if re.fullmatch(r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*", method) is None:
            raise ValueError("Invalid method name")
        for uid, trial in values.items():
            prompt, rep = uid
            def equal(group):
                return int(trial["ids"] == group[uid]["ids"]) if group else None
            yield dict(method=method, prompt=indices[prompt], repeat=rep,
                       output_tokens=trial["count"], seconds=trial["seconds"],
                       verifier_steps=trial["rounds"], accepted=trial["accepted"],
                       skipped_drafter_passes=trial["reused"],
                       reused_first_hits=sum(u and a > 0 for _, a, _, u in trial["events"]),
                       full_seven=sum(k == a == 7 for k, a, _, _ in trial["events"]),
                       native_same=equal(native), serial_same=equal(ref), block_same=equal(block),
                       native_first_difference=drift(native[uid]["ids"], trial["ids"]))


def export(folder, stream):
    info = summarize(folder)["allocation"]
    if (folder / "evaluated.json").exists():
        meta = read(folder / "evaluated.json")
        rows = checked_lines(folder / meta["file"], meta["sha256"])
        cap = 128
    else:
        meta = read(folder / "receipt.json")
        rows = checked_lines(folder / "results.jsonl", meta["results_sha256"])
        cap = read(folder / "identity.json")["cap"]
    writer = None
    for m in metrics(parse(rows, cap)):
        r = dict(job=int(info["slurm"]), **m)
        if writer is None:
            writer = csv.DictWriter(stream, list(r), lineterminator="\n")
            writer.writeheader()
        writer.writerow(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder, sys.stdout)
