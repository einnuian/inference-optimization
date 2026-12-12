"""Collect first-order draft scores at fixed prefixes for a CPU tree study.

Store candidate ranks and reference matches. Omit token identifiers and text.
The first ten prompts use existing A6000 responses. The other twenty use the
separate CPU reference pass. Scores never see the current or future labels.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, digest, panel, read, snapshot, source, target_model
from .extension import visits
from .rivals import RivalDraft, load_rival
from .spine import transition_scores
from .trajectory import TRACE_SHA, progress, references
from .transfer import additional
from .wide import prefix_maps

PASS_SHA = "3c4bb070e9f5044815028c5dd8a97447c070c51c50f4c83aeac0b4827a71fd94"


def transfer_rows(folder, path):
    m = read(folder/"study.json")
    data = folder/"private.jsonl"
    if (m["target"] != TARGET or m["panel"] != PANEL_SHA or m["cap"] != 128
            or m["responses"] != PASS_SHA or sha_file(data) != PASS_SHA):
        raise ValueError("Changed transfer trajectories")
    cases = additional(panel(path, 30, 128, device="cpu")[1])
    items = [json.loads(s) for s in data.read_text().splitlines()]
    for (name, p), item in zip(cases, items, strict=True):
        if item["prompt"] != name or not 2 <= len(item["answer"]) <= 128:
            raise ValueError("Mismatch between prompt and response")
        yield name, p[0].tolist(), item["answer"]


def label(candidates, remaining):
    """Return the target lane or -1 for an unavailable match and for padding."""
    n = min(candidates.size(0), len(remaining))
    dest = candidates.new_full((candidates.size(0),), -1)
    hits = candidates[:n] == candidates.new_tensor(remaining[:n])[:, None]
    rows, lanes = hits.nonzero(as_tuple=True)
    if len(rows) != len(rows.unique()):
        raise ValueError("Duplicate candidates")
    dest[rows] = lanes
    return dest


class TableReader:
    def __init__(self, bridge):
        self.bridge = bridge
        self.write_layer = bridge.write_layer

    def select(self, scores, stash, ids):
        if scores.is_cuda:
            raise ValueError("CPU simulation only")
        v = self.bridge
        cand = scores.argsort(dim=-1, descending=True, stable=True)[:, :16].sort(-1).values
        values = transition_scores(stash, v.norm, cand, ids, v.head, v.tg, v.tsv, v.bias)
        # The published greedy confidence uses the pre-write RMS. Scaling
        # within a row keeps the winner and gives scores for ranking paths.
        scaled = (values-values.amax(-1, keepdim=True)) / stash[1][1:, None, None].clamp_min(1e-6)
        if not torch.isfinite(scaled).all() or not torch.equal(scaled.argmax(-1), values.argmax(-1)):
            raise ValueError("Check DSpine confidence scale")
        self.candidates, self.scores = cand, scaled
        return cand[None].gather(-1, prefix_maps(values.argmax(-1)[None])).squeeze(-1)


def collect(net, draft, prompt, answer):
    from transformers import DynamicCache
    seq = torch.tensor([prompt + answer])
    positions = torch.arange(seq.size(1)+16)[None]
    output = net.model(input_ids=seq, output_hidden_states=True, use_cache=False)
    features = torch.cat([output.hidden_states[i+1] for i in draft.model.target_layer_ids], -1)
    del output
    cache = DynamicCache()
    a, b, work = [], [], []
    for offset in range(len(answer)-1):
        start = len(prompt)+offset
        cur = cache.get_seq_length()
        ids, _ = draft.predict(seq[:, :start+1], start, features[:, cur:start], cache, positions)
        a.append(draft.refiner.scores)
        b.append(label(draft.refiner.candidates, answer[offset+1:]))
        work.append(progress(ids[0].tolist(), answer[offset+1:]))
    return dict(scores=torch.stack(a), target=torch.stack(b), chain=work)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    net = target_model(path, device="cpu", disable_mmap=True)
    (model, bridge), rev = load_rival(args.root, "dspine", net, "cpu")
    draft = RivalDraft((model, TableReader(bridge)), "dspine", "fresh", net)
    cases = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    index = []
    for i, (name, prompt, answer) in enumerate(cases):
        table = collect(net, draft, prompt, answer)
        f = args.out/f"grid-{i:02}.pt"
        torch.save(table, f)
        r = dict(prompt=name, answer=digest(answer), anchors=len(answer)-1, file=f.name,
                 sha256=sha_file(f), rounds=len(visits(table["chain"])))
        index.append(r)
        print(name, r["anchors"], r["rounds"], flush=True)
    if len(index) != (20 if args.transfer else 10):
        raise ValueError("Incomplete trajectories")
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               reference=PASS_SHA if args.transfer else TRACE_SHA, panel=PANEL_SHA, dspine=rev,
               torch=str(torch.__version__), records=index))


if __name__ == "__main__":
    main()
