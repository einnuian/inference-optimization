"""Select compact checkpoints by the consecutive guesses that survive verification."""
from __future__ import annotations

from copy import deepcopy
import json

import torch

from ..candidate_retention import sha_file
from .artifacts import digest, read
from .compact import CompactDraft
from .decode import decode_head
from .supervision import selection, validation_cut

FEATURES = "84aa7076b6b64e77282ef15983227d98c8b16e332a272dd5fd38339231d461b0"


def selection_panel(folder, rows, device):
    """Read only the original 128 reference windows for model selection."""
    receipt = folder / "complete.json"
    if sha_file(receipt) != FEATURES:
        raise ValueError("The registered validation feature set changed")
    manifest = read(receipt)
    panel = []
    with (folder/"predictions.jsonl").open() as stream:
        if sha_file(folder/"predictions.jsonl") != manifest["sha256"]:
            raise ValueError("Validation reference changed")
        for stop in (32, 64, 96, 128):
            file = folder/f"validation-{stop:04d}.pt"
            if sha_file(file) != manifest["features"][file.name]:
                raise ValueError("Validation features changed")
            chunk = torch.load(file, weights_only=True, map_location="cpu")
            if len(chunk) != 32:
                raise ValueError("Incomplete validation chunk")
            for frame, index in zip(chunk, selection(rows, 128)[stop-32:stop]):
                row, label = rows[index], json.loads(next(stream))
                cut, = validation_cut(row, index)
                if (frame["id"] != digest(row["id"]) or label["id"] != frame["id"]
                        or label["cut"] != cut or label["group"] != digest(row["group_id"])
                        or label["panel"] != "selection" or len(frame["greedy"]) != label["length"]
                        or not 1 <= label["length"] <= 7):
                    raise ValueError("Mismatched validation example")
                panel.append(([v.to(device) for v in frame["memory"]],
                              frame["previous"][:1].to(device),
                              torch.tensor(frame["greedy"], device=device)))
    if len(panel) != 128:
        raise ValueError("Incomplete selection panel")
    return panel


def consecutive(ids, truth):
    if ids.ndim != 1 or truth.ndim != 1 or not 1 <= len(truth) <= len(ids):
        raise ValueError("Invalid greedy continuation")
    # Stop at the first disagreement. An early EOS can shorten the reference.
    hit = (ids[:len(truth)] == truth).long().cumprod(0)
    return torch.stack([hit.sum(), hit[0], hit[1] if len(hit)>1 else hit.new_zeros(()),
                        hit.new_tensor(len(hit)>1), hit.new_tensor(len(hit))])


@torch.inference_mode()
def validate_rollout(student, target, panel, stopped):
    """Match the deployed BF16 draft path and preserve the FP32 training weights."""
    model = deepcopy(student).eval().bfloat16()
    draft = CompactDraft(model, target, "fresh")
    events = []
    for features, first, truth in panel:
        if stopped():
            return None
        memory = model.memory(features)
        pred = model(memory, first.new_tensor([len(memory)]), draft.embed(first))
        ids = decode_head(draft, draft.logits(pred), first)[0]
        events.append(consecutive(ids, truth))
    hits, one, two, pairs, possible = torch.stack(events).sum(0).tolist()
    return dict(matched=hits, windows=len(events), possible=possible, mean=hits/len(events),
                first=[one, len(events)], both=[two, pairs])


def selection_score(metrics):
    if "matched" in metrics:
        return (metrics["matched"], metrics["both"][0], metrics["first"][0])
    return (metrics["first"][0], metrics["second"][0], -metrics["kl"])
