"""Cross Qwen history states and references at exactly the same Compact starts."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import read
from .branch_confirm import COUNT, EOS, PROTOCOLS, frames, per_case, prepare
from .branch_summary import LOCK, checked, verified
from .paired import export
from .rounding import platform


MATCHES = "b459ee3b6c644f1a8006c498a13c5532651d3c4d1032c7bcc05b995b987a54f6"


def baseline(lock, replay):
    if sha_file(replay/"matches.csv") != MATCHES:
        raise ValueError("The reference contrasts require the exact two-protocol replay")
    rows = verified(lock, replay)
    _, agreement = checked(rows, COUNT)
    return rows, {i for i, (same, _) in agreement.items() if not same}


def changed(i, pair, models, drafts, original):
    """Rescore only discordant windows. First reproduce both original score rows."""
    if (pair[0]["greedy"] == pair[1]["greedy"] or
            not torch.equal(pair[0]["previous"], pair[1]["previous"])):
        raise ValueError("Need different references with one common anchor")
    if per_case(i, pair, models, drafts) != original:
        raise ValueError(f"Original diagonal changed at window {i}")
    swapped = tuple(dict(frame, greedy=pair[1-j]["greedy"]) for j, frame in enumerate(pair))
    return per_case(i, swapped, models, drafts)


def combine(original, swapped, groups=COUNT):
    """The crossed cells are known exactly where the continuation IDs coincide."""
    lengths, agreement = checked(original, groups)
    off = iter(swapped)
    crossed, output = [], []
    first, second = PROTOCOLS
    for row in original:
        i, p = row["window"], row["protocol"]
        other = second if p == first else first
        cell = row if agreement[i][0] else next(off, None)
        if cell is None or any(cell[k] != row[k] for k in
                               ("window", "protocol", "model", "seed", "common",
                                "same_reference", "roots15", "roots31")):
            raise ValueError("Missing, reordered or incompatible crossed prediction")
        if row["common"] and cell["first_rank"] != row["first_rank"]:
            raise ValueError("First rank changed at a shared first reference token")
        for k in ("chain", "base", *(x for x in row if x.startswith("tree"))):
            if min(row[k], row["common"]) != min(cell[k], row["common"]):
                raise ValueError("Changed path before the two references diverge")
        crossed.append(cell)
        output.extend([dict(row, reference=p), dict(cell, reference=other)])
    if next(off, None) is not None:
        raise ValueError("Unexpected crossed prediction")
    switched = checked(crossed, groups)[0]
    if any(switched[i, p] != lengths[i, second if p == first else first] for i, p in lengths):
        raise ValueError("Mismatched continuation length after swapping labels")
    return output


@torch.inference_mode()
def run(args):
    args.checksum = LOCK
    original, selected = baseline(args.lock, args.replay)
    plan, cases, hashes, net, models, drafts = prepare(args)
    folder = args.root/"data/local-round1"
    rows = []
    with closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                 split="validation_selection", revision=TARGET)) as valid:
        if valid.sha256 != read(folder/"manifest.json")["files"][valid.path.name]:
            raise ValueError("Changed source rows")
        for i in sorted(selected):
            case = cases[i-1]
            pair = frames(net, valid[case["index"]], case, set(EOS))
            expected = [v for v in original if v["window"] == i]
            rows.extend(changed(i, pair, models, drafts, expected))
            print("CROSS", i, len(rows), flush=True)
    combine(original, rows)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"swapped.csv"
    path.write_text(export(rows))
    write_json(args.out/"study.json", dict(plan, release=os.environ["REUSE_COMMIT"], lock=LOCK,
               weights=hashes, platform=platform(), matches=MATCHES, changed=sorted(selected),
               swapped=sha_file(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "study", "lock", "replay", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
