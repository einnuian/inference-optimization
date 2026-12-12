"""Hold the original seven-slot block fixed in the attention graph and probe extra positions.

At every layer, the new queries can read only the old block and its history.
The original queries see exactly their trained neighborhood. The mask makes the
dependency graph invariant; different floating point kernels can still change logits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .decode import decode_head
from .pilot import append, load_model
from .trajectory import TRACE_SHA, paths, progress, references

CORE = 7


def visibility(width, mode, device):
    if not CORE <= width <= 15:
        raise ValueError("Require 7–15 proposal slots")
    q = torch.arange(width, device=device)[:, None]
    k = q.T
    if mode == "open":
        return torch.ones(width, width, dtype=torch.bool, device=device)
    if mode == "read":
        return (k < CORE).expand(width, -1)
    if mode == "tail":
        return (k < CORE) | (q >= CORE)
    if mode == "stair":
        return (k < CORE) | (q >= k)
    raise ValueError(mode)


def view(starts, n, width, mode):
    """No reference continuation token or other anchor is visible to any query."""
    pos, mask = paths(starts, n, width, False)
    allow = visibility(width, mode, starts.device)
    mask[..., n:] &= allow.repeat(len(starts), len(starts))
    return pos, mask


def scores(draft, features, tokens, starts, width, mode, *, return_states=False):
    n = tokens.size(1)
    pos, mask = view(starts, n, width, mode)
    noise = tokens.new_full((len(starts), width), draft.mask_token_id)
    noise[:, 0] = tokens[0, starts]
    h = draft._forward_backbone(
        target_hidden_states=features, noise_embedding=draft.embed_tokens(noise.reshape(1, -1)),
        position_ids=torch.cat([torch.arange(n, device=tokens.device)[None], pos], 1),
        attention_mask=mask, use_cache=False, is_causal=False)
    base = draft.compute_logits(h).reshape(len(starts), width, -1)
    if return_states:
        return base, h.reshape(len(starts), width, -1)
    return base


def shortlist(model, base, anchor, k):
    """Approximate only the candidate generation part. Keep Qwen verification intact."""
    v, ids = torch.topk(base, k, dim=-1, sorted=False)
    head = model.markov_head
    w2 = head.markov_w2.weight[ids]
    prev = anchor
    choices = []
    for row in range(base.size(1)):
        bias = (w2[:, row] @ head.markov_w1(prev)[:, :, None]).squeeze(-1)
        values = v[:, row] + bias
        # Ties resolve to the minimum vocabulary ID within the retained set.
        prev = torch.where(values == values.max(-1, keepdim=True).values,
                           ids[:, row], base.size(-1)).amin(-1)
        choices.append(prev)
    return torch.stack(choices, dim=-1)


def counts(guesses, answer):
    return [progress(g, answer[j+1:]) for j, g in enumerate(guesses)]


def visits(work):
    n, trace = 0, []
    while n < len(work):
        if not 1 <= work[n] <= len(work)-n:
            raise ValueError("Invalid progress step")
        trace.append(n)
        n += work[n]
    return trace


@torch.inference_mode()
def study(target, model, prompt, answer):
    seq = torch.tensor([prompt+answer], device=next(model.parameters()).device)
    starts = torch.arange(len(prompt), seq.size(1)-1, device=seq.device)
    last = seq[0, starts]
    out = target.model(input_ids=seq, output_hidden_states=True, use_cache=False)
    features = torch.cat([out.hidden_states[i+1] for i in model.target_layer_ids], dim=-1)
    del out
    trained = scores(model, features, seq, starts, 7, "open")
    original = decode_head(model, trained, last)
    work = {"trained-7": counts(original.tolist(), answer)}
    row_matches = {}
    def add(guesses, mode, widths):
        row_matches[mode] = int((guesses[:, :CORE] == original).sum())
        for width in widths:
            work[f"{mode}-{width}"] = counts(guesses[:, :width].tolist(), answer)
    add(shortlist(model, trained, last, 64), "shortlist", (7,))
    extra = decode_head(model, trained[:, -1:].expand(-1, 8, -1), original[:, -1])
    add(torch.cat([original, extra], dim=-1), "last", (11, 15))
    del trained
    for mode in ("open", "tail", "stair", "read"):
        base = scores(model, features, seq, starts, 15, mode)
        guesses = decode_head(model, base, last)
        add(guesses, mode, (11, 15))
        if mode in ("read", "stair"):
            add(shortlist(model, base, last, 64), mode+"64", (11, 15))
        del base
    rounds = {k: len(visits(w)) for k, w in work.items()}
    return dict(rounds=rounds, anchors=len(starts), row_matches=row_matches,
                total=original.numel(), progress=work)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, choices=(128, 256), default=128)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    inputs = list(references(args.root, path, args.cap))
    target = target_model(path, device="cpu", disable_mmap=True)
    ckpt, rev = resolve(args.root, "dspark")
    model = load_model(ckpt, "dspark", device="cpu", disable_mmap=True)
    rows = []
    with (args.out / "paths.jsonl").open("x") as f:
        for key, prompt, answer in inputs:
            row = study(target, model, prompt, answer)
            append(f, dict(prompt=key, **row))
            rows.append(row)
            print(key, row["rounds"], row["row_matches"], row["total"])
    agg = {k: sum(r["rounds"][k] for r in rows) for k in rows[0]["rounds"]}
    print("Verifier rounds", agg)
    write_json(args.out / "study.json", dict(
        source=TRACE_SHA, target=TARGET, drafter=rev, panel=PANEL_SHA, cap=args.cap,
        trajectories=sha_file(args.out / "paths.jsonl"), rounds=agg))


if __name__ == "__main__":
    main()
