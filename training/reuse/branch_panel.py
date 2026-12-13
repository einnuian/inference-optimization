"""Freeze new groups for a prospective test of first-token coverage at update 256."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from ..completed_corpus import verify_lineage
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, panel, read, snapshot
from .diagnostic import groups
from .math_panel import verified
from .supervision import validation_cut
from .train import DATA_SHA, check_data
from .validation_sample import EXPECTED_INPUTS, EXPECTED_ROWS, SIZE, choose, origin_index, verify_splits
from .width_students import COHORTS

COUNT = 256
REGISTER = dict(primary="history_minus_dense_first_eight", inputs="recorded_causal",
                size=COUNT, seeds=[42, 43, 44], step=256, resamples=10000, seed=20261213,
                unit="group", checkpoints=digest(COHORTS))


def panel_rows(valid, selected, old, math_hashes, origin, training_shards):
    """Preserve the older sample and establish the exact scope of the exclusion."""
    prior = {i for _, i in old} | {r["index"] for r in selected[:SIZE]}
    blocked = {digest(valid[i]["prompt_ids"]) for i in prior} | set(math_hashes)
    used = {digest(valid[i]["group_id"]) for i in prior}
    conversations = {digest(valid[i]["conversation_id"]) for i in prior}
    locked = []
    for r in selected[SIZE:]:
        row = valid[r["index"]]
        if (r["prompt"] != digest(row["prompt_ids"]) or r["group"] != digest(row["group_id"])
                or r["conversation"] != digest(row["conversation_id"])
                or r["length"] != len(row["prompt_ids"]) or r["source"] != row["source"]):
            raise ValueError("New prompt, group or source changed")
        if r["prompt"] in blocked or r["group"] in used or r["conversation"] in conversations:
            raise ValueError("Repeated prompt, conversation or group in the confirmation panel")
        blocked.add(r["prompt"])
        used.add(r["group"])
        conversations.add(r["conversation"])
        cut, = validation_cut(row, r["index"])
        prefix = row["prompt_ids"]+row["completion_ids"][:cut]
        if len(prefix) < 2 or not 0 <= cut < len(row["completion_ids"]):
            raise ValueError("Missing history, anchor or continuation")
        locked.append(dict(r, turn=digest(row["id"]), cut=cut, prefix=digest(prefix),
                           limit=min(7, len(row["completion_ids"])-cut), shard=origin[row["id"]][0]))
    if len({r["prefix"] for r in locked}) != len(locked):
        raise ValueError("Identical token prefix in distinct conversations")
    shards = {r["shard"] for r in locked}
    stats = dict(prior_turns=len(prior), prior_groups=len(used)-len(locked),
                 groups=len(locked), conversations=len(locked), exports=len(shards),
                 shared_training_exports=len(shards & training_shards),
                 sources=dict(Counter(r["source"] for r in locked)))
    return stats, locked


def freeze(root, study):
    """Check every training and validation turn against its original generated export."""
    from transformers import AutoTokenizer
    path = snapshot(root)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    questions = {digest(q.ids) for q in verified(root, tok, study)}
    if len(questions) != 32:
        raise ValueError("Expected all 32 arithmetic inputs")
    folder = root/"data/local-round1"
    with (closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as training,
          closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(folder, training, valid)
        manifest = read(folder/"manifest.json")
        verify_lineage(folder, manifest)
        origin = origin_index(manifest)
        forbidden, audit = verify_splits(training, valid, origin)
        original = read(folder/"original-screen/manifest.json")["totals"]
        excluded = sum(v.get("excluded_turns", 0) for v in original.values())
        if audit["generated"] != sum(audit["turns"])+excluded:
            raise ValueError("Generated counts changed")
        shards = {origin[training[i]["id"]][0] for i in range(len(training))}
        warm, mixed = panel(path, 30, 128, device="cpu")
        forbidden.update(digest(x[0].tolist()) for _, x in warm+mixed)
        old = groups(valid)
        selected = choose(valid, [i for _, i in old], forbidden, count=SIZE+COUNT)
        previous = [valid[r["index"]]["prompt_ids"] for r in selected[:SIZE]]
        if digest(selected[:SIZE]) != EXPECTED_ROWS or digest(previous) != EXPECTED_INPUTS:
            raise ValueError("Previous 64-prompt sample changed")
        detail, locked = panel_rows(valid, selected, old, questions, origin, shards)
    if len(locked) != COUNT or any(r["prompt"] in forbidden for r in locked):
        raise ValueError("Missing groups or reused training or development prompt")
    return dict(register=REGISTER, data=DATA_SHA, target=TARGET, arithmetic=sha_file(study/"panel.json"),
                split=dict(audit, excluded_turns=excluded), panel=detail, identity=digest(locked)), locked


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "study", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    info, rows = freeze(args.root, args.study)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"members.json", rows)
    write_json(args.out/"panel.json", dict(info, release=os.environ["REUSE_COMMIT"],
               members=sha_file(args.out/"members.json")))
    print("LOCKED", info["panel"], info["identity"], flush=True)


if __name__ == "__main__":
    main()
