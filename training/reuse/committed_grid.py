"""Reconstruct one Compact grid at each committed Qwen prefix in a private capture.

Only the previous hidden states and the current token enter the proposal. The
target lane labels and the teacher projection are computed after the proposal.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import torch
from torch import nn

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read, snapshot
from .compact import CompactDraft, Config
from .diagnostic import read_compact
from .greedy_states import CAP, TAPS, VERSION, offsets, validate
from .grid import label
from .leaf_value import measure, table_moves
from .mtp_tree import propose
from .native_panel import validate_ids
from .pilot import append
from .verified_arms import location

CAPTURE = "cca46cebe54b5748b71cad52b0ba65ab2b4d0ae9"
RULE = "compact-recursive-16-global-31-v1"
BATCH = 32


class FrozenReadout:
    """Load only Qwen's frozen table and output matrix from a verified snapshot."""
    def __init__(self, path):
        from safetensors import safe_open
        mapping = read(path/"model.safetensors.index.json")["weight_map"]
        def tensor(key):
            with safe_open(path/mapping[key], framework="pt", device="cpu") as f:
                t = f.get_tensor(key)
                if t.shape != (Config().vocab, Config().target) or t.dtype != torch.bfloat16:
                    raise ValueError("Unexpected frozen matrix")
                return t.clone()
        self.embed = nn.Embedding.from_pretrained(tensor("model.embed_tokens.weight"))
        self.head = nn.Linear(Config().target, Config().vocab, bias=False, device="meta")
        self.head.weight = nn.Parameter(tensor("lm_head.weight"), requires_grad=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def checked_part(directory, shard, plan):
    validate(plan)
    part = directory/f"part-{shard:02}"
    manifest = read(part/"complete.json")
    log = part/"capture.jsonl"
    sig = manifest["signature"]
    if (sig["release"] != CAPTURE or sig["plan"] != plan["identity"] or sig["protocol"] != VERSION
            or manifest["sha256"] != sha_file(log) or manifest["count"] != len(offsets(shard))):
        raise ValueError("Wrong or incomplete Qwen capture")
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    for j, r in zip(offsets(shard), rows, strict=True):
        prompt = plan["rows"][j]
        if ((r["i"], r["split"], r["prompt"]) != (j, prompt["split"], prompt["prompt"])
                or r["signature"] != sig):
            raise ValueError("Prompt or capture order changed")
    return manifest, rows


def load_capture(path, row, prompt, eos):
    if sha_file(path) != row["sha"]:
        raise ValueError("Capture file changed")
    data = torch.load(path, map_location="cpu", weights_only=True)
    y, base, x = data["answer"], data["base"], data["features"]
    validate_ids(y, CAP, eos)
    if (data["prompt"] != row["prompt"] or digest(y) != row["answer"]
            or row["length"] != len(y) or row["capped"] != (y[-1] not in eos)
            or base != min(Config().window, prompt["length"]) or data["taps"] != TAPS
            or x.shape != (len(TAPS), base+len(y)-1, Config().target) or x.dtype != torch.bfloat16
            or not torch.isfinite(x).all()):
        raise ValueError("Inconsistent stored features or answer")
    return base, x, y


def proposal(draft, history, anchors, ids):
    if anchors.shape != ids.shape or not len(ids) or min(anchors.tolist()) < 1 or max(anchors.tolist()) > history.shape[1]:
        raise ValueError("Invalid causal anchor")
    memory = draft.model.memory(history.unbind(0))
    scores = draft.logits(draft.model(memory, anchors, draft.embed(ids)))
    return propose(draft.markov_head, scores, ids, "recursive")


def labels(candidates, answer):
    n, d, _ = candidates.shape
    if len(answer) != n+1:
        raise ValueError("Expected one grid per nonterminal anchor")
    result = candidates.new_full((n, d), -1)
    for i in range(n):
        result[i] = label(candidates[i], answer[i+1:])
    return result


@torch.inference_mode()
def table(draft, base, x, answer, batch=BATCH):
    """Compare a batched CPU replay with independent single-prefix calls."""
    c = draft.model.c
    n = len(answer)-1
    if n < 0 or batch < 1 or x.shape != (len(c.taps)+1, base+n, c.target) or not 1 <= base <= c.window:
        raise ValueError("Unexpected history dimensions")
    if not n:
        return {}, Counter()
    anchors = torch.tensor(answer[:-1], device=x.device)
    chunks = []
    for i in range(0, n, batch):
        end = min(n, i+batch)
        # The final view is the teacher's last hidden layer. Exclude it and
        # all rows at or after the last anchor in the batch from draft input.
        indexes = torch.arange(base+i, base+end, device=x.device)
        chunks.append(proposal(draft, x[:-1, :base+end-1], indexes, anchors[i:end]))
    choices = torch.cat([g.candidates for g in chunks])
    scores = torch.cat([g.scores for g in chunks])
    if (choices.shape != (n, c.slots, 16) or scores.shape != (n, c.slots, 16, 16)
            or not torch.isfinite(scores).all()
            or (choices.sort(-1).values.diff(dim=-1) <= 0).any()):
        raise ValueError("Incomplete or ambiguous transition grid")
    truth = labels(choices, answer)
    summary = Counter(anchors=n)
    # The teacher can round differently when projecting a full batch.
    for i in range(0, n, batch):
        end = min(n, i+batch)
        target = anchors.new_tensor(answer[i+1:end+1])
        logits = draft.head(x[-1, base+i:base+end])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite teacher readout")
        changed = (logits.argmax(-1) != target).nonzero().flatten()
        summary["teacher_batch_changes"] += len(changed)
        for j in changed.tolist():
            original = draft.head(x[-1, base+i+j].view(1, -1))
            summary["teacher_single_changes"] += int(original.argmax() != target[j])
    for i in sorted({0, n//2, n-1}):
        stop = base+i
        begin = max(0, stop-c.window)
        single = proposal(draft, x[:-1, begin:stop], anchors.new_tensor([stop-begin]), anchors[i:i+1])
        summary["single_probes"] += 1
        summary["shortlist_changes"] += int(not torch.equal(single.candidates[0], choices[i]))
        summary["score_changes"] += int(not torch.equal(single.scores[0], scores[i]))
    return dict(candidates=choices, scores=scores, target=truth), summary


def run(args):
    plan = read(args.states/"inputs.json")
    part, inputs = checked_part(args.states, args.shard, plan)
    model_path, name, expected = location(args, args.model)
    receipt = None if args.model.startswith("matched") or args.model == "plain-64" else read(model_path.parent/"trained.json")
    actual, model, sha = read_compact(model_path, receipt=receipt)
    if (actual, sha) != (name, expected):
        raise ValueError("Changed Compact checkpoint")
    path = snapshot(args.root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    draft = CompactDraft(model, FrozenReadout(path), "fresh")
    sig = dict(rule=RULE, batch=BATCH, capture=digest(part), split=plan["identity"], checkpoint=sha,
               key=args.model, release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__),
               threads=torch.get_num_threads(), cpu=torch.backends.cpu.get_cpu_capability())
    out = args.out/f"part-{args.shard:02}"
    out.mkdir(parents=True, exist_ok=True)
    log = out/"grids.jsonl"
    done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    for row, ref in zip(done, inputs[:len(done)], strict=True):
        if (row["signature"] != sig or row["i"] != ref["i"] or row["source"] != ref["sha"]
                or row["sha"] != sha_file(out/f'{row["i"]:04}.pt')):
            raise ValueError("Resume mismatch")
    print("START", len(done), sig, flush=True)
    with log.open("a") as stream:
        for ref in inputs[len(done):]:
            j = ref["i"]
            start = time.monotonic()
            src = args.states/f"part-{args.shard:02}"/f"{j:04}.pt"
            base, features, answer = load_capture(src, ref, plan["rows"][j], eos)
            grid, checks = table(draft, base, features, answer)
            bounds = measure(table_moves(grid, (8,))[8]) if grid else measure([])
            dest = out/f"{j:04}.pt"
            tmp = dest.with_suffix(".partial")
            torch.save(dict(prompt=ref["prompt"], answer=ref["answer"], **grid), tmp)
            tmp.replace(dest)
            append(stream, dict(signature=sig, i=j, source=ref["sha"], split=ref["split"],
                                sha=sha_file(dest), checks=checks, bounds=bounds))
            print("GRID", j, round(time.monotonic()-start, 2), dict(checks), flush=True)
    write_json(out/"complete.json", dict(signature=sig, count=len(inputs), sha256=sha_file(log)))


def main():
    p = argparse.ArgumentParser()
    for name in ("root", "states", "out", "match"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--dense", type=Path)
    p.add_argument("--model", choices=("matched-4608", "matched-2304", "plain-64", "plain-512",
                                      "read-64", "adapter-64", "read-512", "adapter-512"), required=True)
    p.add_argument("--shard", type=int, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
