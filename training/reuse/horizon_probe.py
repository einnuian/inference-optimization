"""Quantify first-block changes before fitting a longer Compact model."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .compact import CompactDraft
from .decode import decode_head
from .diagnostic import read_compact
from .horizons import resize
from .paired import export
from .selection import FEATURES, consecutive, selection_panel
from .train import check_data
from .verified_arms import location

PARENTS = ("matched-4608", "plain-512", "read-64", "adapter-64")
ARMS = ("original", "open", "nested", "perturbed")


def original(args, key):
    """Verify using the normal inference reader, then recover unrounded training tensors."""
    path, name, expected = location(args, key)
    separate = key != "plain-64" and not key.startswith("matched-")
    receipt = read(path.parent/"trained.json") if separate else None
    actual, model, sha = read_compact(path, receipt=receipt)
    if (actual, sha) != (name, expected) or model.c.slots != 7:
        raise ValueError("Changed source checkpoint")
    raw = torch.load(path, weights_only=True, map_location="cpu")["model"]
    if (raw.keys() != model.state_dict().keys() or any(
            p.dtype != torch.float32 or not torch.equal(p.bfloat16(), model.state_dict()[k])
            or not torch.isfinite(p).all() for k, p in raw.items())):
        raise ValueError("Invalid source precision or parameters")
    model.float().load_state_dict(raw, strict=True)
    return model.requires_grad_(True), sha


def students(parent):
    control = resize(parent, 15, nested=False)
    nested = resize(parent, 15)
    if any(not torch.equal(v, control.state_dict()[k]) for k, v in nested.state_dict().items()):
        raise ValueError("The mask control must share every parameter")
    changed = deepcopy(nested)
    with torch.no_grad():
        changed.positions[7:].mul_(-7.)
    return dict(zip(ARMS, (parent, control, nested, changed), strict=True))


@torch.inference_mode()
def window(arm, features, first):
    m = arm.model
    memory = m.memory(features)
    at = first.new_tensor([len(memory)])
    pred = m(memory, at, arm.embed(first))
    ids = decode_head(arm, arm.logits(pred), first)
    if ids.shape != (1, m.c.slots) or not torch.isfinite(pred).all():
        raise ValueError("Invalid draft shape or scores")
    return pred[0], ids[0]


@torch.inference_mode()
def compare(parent, target, panel):
    if not panel or parent.c.slots != 7:
        raise ValueError("Expected scored windows and the initial seven positions")
    arms = {k: CompactDraft(m, target, "fresh") for k, m in students(parent).items()}
    for i, (h, anchor, truth) in enumerate(panel):
        outputs = {k: window(m, h, anchor) for k, m in arms.items()}
        for a, b in zip(outputs["nested"], outputs["perturbed"], strict=True):
            if not torch.equal(a[:7], b[:7]):
                raise ValueError("The appended position vectors changed the protected prefix")
        original, initial = outputs["original"]
        for key, (pred, ids) in outputs.items():
            delta = pred[:7].float()-original.float()
            hit, one, two, pairs, possible = consecutive(ids[:7], truth).tolist()
            yield dict(window=i, arm=key, hit=hit, first=one, both=two,
                       pairs=pairs, possible=possible, reaches_seven=int(hit == 7),
                       max_change=float(delta.abs().max()),
                       changed_positions=int((delta != 0).any(-1).sum()),
                       changed_tokens=int((ids[:7] != initial).sum()),
                       changed_window=int(not torch.equal(ids[:7], initial)))


def summarize(rows, expected=128):
    groups = {}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm]
        if [x["window"] for x in r] != list(range(expected)):
            raise ValueError("Repeated or missing window")
        agg = Counter()
        for x in r:
            agg.update({k: v for k, v in x.items() if k not in ("window", "arm", "max_change")})
        groups[arm] = dict(**agg, max_change=max(x["max_change"] for x in r))
    if (len(rows) != expected*len(ARMS) or groups["perturbed"] != groups["nested"]
            or groups["original"]["changed_positions"] or groups["original"]["changed_tokens"]):
        raise ValueError("Unexpected control results")
    return groups


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "match", "features", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = snapshot(args.root)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(folder, train, valid)
        panel = selection_panel(args.features, valid, "cpu")
    net = target_model(path, device="cpu", disable_mmap=True)
    summary, hashes = {}, {}
    for key in PARENTS:
        m, hashes[key] = original(args, key)
        print("PARENT", key, hashes[key], flush=True)
        rows = list(compare(m.requires_grad_(False).eval().bfloat16(), net, panel))
        out = args.out/f"{key}.csv"
        out.write_text(export(rows))
        summary[key] = dict(measures=summarize(rows), sha256=sha_file(out))
        print("CHECK", key, summary[key]["measures"], flush=True)
    write_json(args.out/"complete.json", dict(hashes=hashes, studies=summary,
               panel=FEATURES, identity=digest(hashes), revision=os.environ["REUSE_COMMIT"],
               torch=str(torch.__version__), threads=torch.get_num_threads(),
               cpu=torch.backends.cpu.get_cpu_capability(), job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    main()
