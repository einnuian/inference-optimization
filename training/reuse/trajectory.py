"""Fixed-output counterfactual study. The oracle uses future labels and never serves requests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL, PANEL_SHA, read, resolve, snapshot, source, target_model
from .decode import decode_head
from .pilot import append, load_model


TRACE = ("study-local-round1-corrections-a6000-20261209/experiment2-head-conditioned-s42/"
         "response-screen/step-64/A6000/job-14321865-ac1239155d4042039f991c00563f1d4f/")
TRACE_SHA = "7367a3009e021b0b623e424d1d792164bb730870c697877ba7e0291853be42ba"
WIDTH = 7


def references(root, path, cap):
    from transformers import AutoTokenizer
    folder = root / TRACE
    trace = folder / "responses.jsonl"
    summary, info = read(folder / "summary.json"), read(folder / "run.json")
    if (sha_file(trace) != TRACE_SHA or summary["responses_sha256"] != TRACE_SHA or
            info["target_revision"] != TARGET or sha_file(PANEL) != PANEL_SHA):
        raise ValueError("Reference trajectory changed")
    prompts = read(PANEL)["rows"][0:30:3]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    for p in prompts:
        trials = [r for r in rows if r["id"] == p["id"] and r["arm"] == "qwen" and r["mode"] == "greedy"]
        ids = list(tokenizer.apply_chat_template(p["messages"], tokenize=True, return_dict=False,
                                                add_generation_prompt=True, enable_thinking=False))
        if (len(trials) != 2 or any(t["prompt_ids"] != ids for t in trials)
                or trials[0]["completion_ids"] != trials[1]["completion_ids"]):
            raise ValueError(f"Missing or unstable serial trajectory for {p['id']}")
        answer = trials[0]["completion_ids"][:cap]
        if len(answer) < 2:
            raise ValueError("No continuation")
        yield p["id"], ids, answer


def paths(starts, length, width, causal):
    """Queries see strictly earlier reference KV and their own isolated branch."""
    dev = starts.device
    off = torch.arange(width, device=dev)
    pos = (starts[:, None]+off).reshape(-1)
    left = torch.arange(length, device=dev)[None, :] < starts.repeat_interleave(width)[:, None]
    groups = torch.arange(len(pos), device=dev)//width
    right = groups[:, None] == groups[None, :]
    if causal:
        right.tril_()
    return pos[None, :], torch.cat([left, right], dim=-1)[None, None]


def progress(draft, truth):
    """Number of additional answer tokens committed, counting the correction or bonus."""
    if len(truth) < 1:
        raise ValueError("A terminal anchor needs no verification")
    for j, (guess, y) in enumerate(zip(draft, truth)):
        if guess != y:
            return j+1
    return min(len(draft)+1, len(truth))


def predict(model, features, seq, anchors):
    pos, mask = paths(anchors, seq.size(1), WIDTH, causal=False)
    noise = seq.new_full((len(anchors), WIDTH), model.mask_token_id)
    noise[:, 0] = seq[0, anchors]
    hidden = model._forward_backbone(
        target_hidden_states=features, noise_embedding=model.embed_tokens(noise.reshape(1, -1)),
        position_ids=torch.cat([torch.arange(seq.size(1), device=seq.device)[None], pos], 1),
        attention_mask=mask, use_cache=False, is_causal=False)
    scores = model.compute_logits(hidden).reshape(len(anchors), WIDTH, -1)
    guesses = decode_head(model, scores, noise[:, 0])
    return scores, guesses


def after_rejection(model, scores, anchor, d):
    # Group identical offsets so the first-order repair uses only valid base rows.
    new = torch.zeros_like(scores[:, :, 0], dtype=torch.long)
    for shift in range(1, WIDTH):
        take = d == shift
        if take.any():
            new[take, shift:] = decode_head(model, scores[take, shift:], anchor[take])
    return new


def counterfactuals(target, cache, seq, starts, old, d):
    """Calculate verifier votes under each rejected continuation, in disjoint branches."""
    if not len(starts):
        return [], []
    # The first input is the rejected guess at index d-1. Its logit predicts index d.
    # Pad queries after the last useful vote. Causality excludes them from earlier rows.
    width = WIDTH-1
    indices = d[:, None]-1 + torch.arange(width, device=d.device)
    rejected_inputs = old.gather(1, indices.clamp_max(WIDTH-1))
    positions, mask = paths(starts, seq.size(1), width, causal=True)
    result = target.model(input_ids=rejected_inputs.reshape(1, -1), position_ids=positions,
                          past_key_values=cache, use_cache=True, attention_mask={"full_attention": mask})
    logits = target.get_output_embeddings()(result.last_hidden_state)[0]
    values, _ = torch.topk(logits, 2, dim=-1)
    # Match argmax tie-breaking exactly, even where topk picks another tied ID.
    argmax = logits.argmax(-1).reshape(-1, width)
    margin = (values[:, 0]-values[:, 1]).reshape(-1, width)
    return argmax.tolist(), margin.tolist()


def audit_isolation(draft, feat, ids, anchors, guesses):
    """Compare masked proposals with the author's ordinary noncausal block."""
    agree, total = 0, 0
    for j in {0, len(anchors)//2, len(anchors)-1}:
        a = int(anchors[j])
        noise = ids.new_full((1, WIDTH), draft.mask_token_id)
        noise[:, 0] = ids[:, a]
        h = draft._forward_backbone(
            target_hidden_states=feat[:, :a], noise_embedding=draft.embed_tokens(noise),
            position_ids=torch.arange(a+WIDTH, device=ids.device)[None],
            attention_mask=None, use_cache=False, is_causal=False)
        direct, _ = draft.sample_draft_tokens(
            draft.compute_logits(h), first_prev_token_ids=noise[:, 0],
            hidden_states=h, temperature=0.)
        agree += int((direct[0] == guesses[j]).sum())
        total += WIDTH
    return [agree, total]


@torch.inference_mode()
def one(target, draft, prompt, answer, check=True):
    dev = next(target.parameters()).device
    seq = torch.tensor([prompt+answer], device=dev)
    start = len(prompt)
    anchors = torch.arange(start, seq.size(1)-1, device=dev)
    y = target.model(input_ids=seq, output_hidden_states=True, use_cache=True)
    features = torch.cat([y.hidden_states[i+1] for i in draft.target_layer_ids], dim=-1)
    cache = y.past_key_values
    teacher_top = target.get_output_embeddings()(y.last_hidden_state[:, start:-1]).argmax(-1)
    teacher_agrees = int((teacher_top == seq[:, start+1:]).sum())
    del y
    base, ids = predict(draft, features, seq, anchors)
    accuracy = audit_isolation(draft, features, seq, anchors, ids) if check else []
    del features
    proposals = ids.tolist()
    counts = [progress(g, answer[j+1:]) for j, g in enumerate(proposals)]
    repairable = [j for j, n in enumerate(counts) if n < WIDTH and j+n < len(anchors)]
    events = [dict(fresh=n) for n in counts]
    if not repairable:
        return events, teacher_agrees, accuracy
    take = anchors.new_tensor(repairable)
    d = anchors.new_tensor([counts[j] for j in repairable])
    pos = anchors[take]+d
    corrected = seq[0, pos]
    new = after_rejection(draft, base[take], corrected, d).tolist()
    del base
    votes, margins = counterfactuals(target, cache, seq, pos, ids[take], d)
    for row, j in enumerate(repairable):
        offset = counts[j]
        original = proposals[j][offset:]
        fixed = new[row][offset:]
        verify = votes[row][:len(original)]
        truth = answer[j+offset+1:]
        same = fixed[0] == original[0]
        if same and fixed != original:
            raise ValueError("Corrected greedy chain failed to stay coalesced")
        support = 0
        for a, b in zip(original, verify):
            if a != b:
                break
            support += 1
        events[j].update(left=len(original), copy=progress(original, truth),
                         repair=progress(fixed, truth), votes=progress(verify, truth),
                         rejoin=same, support=support,
                         min_margin=min(margins[row][:min(len(original), 2)]))
    return events, teacher_agrees, accuracy


def decisions(event, policy):
    """Actions available immediately after the fresh verify. Each skips at most one pass."""
    if "left" not in event or policy == "fresh":
        return []
    enough = event["left"] >= 4
    agreement, rejoin = event["support"] >= 2, event["rejoin"]
    if policy in ("repair", "copy", "votes"):
        return [policy]
    if policy == "oracle-copy":
        return ["copy"]
    if policy == "oracle-repair":
        return ["repair"]
    if policy == "oracle-mix":
        return ["copy", "repair", "votes"]
    if policy == "agreement":
        return ["copy"] if enough and agreement else []
    if policy == "rejoin":
        return ["copy"] if enough and rejoin else []
    if policy == "supported":
        return ["copy"] if enough and agreement and rejoin else []
    raise ValueError(policy)


def solve(events, share, policy):
    """Minimize normalized work on a fixed trajectory. A fresh round costs one unit.

    Each edge covers one fresh round and optionally one recycled round. Only the
    oracle may compare edges using their true costs downstream.
    """
    if not 0 <= share <= 1:
        raise ValueError("An avoided fraction must lie between zero and one")
    size = len(events)
    dp = [None]*size + [(0., 0, 0)]
    for i in range(size-1, -1, -1):
        e = events[i]
        j = i + e["fresh"]
        if not i < j <= size:
            raise ValueError("Invalid fresh step")
        cost, passes, skipped = dp[j]
        options = [(1+cost, 1+passes, skipped)]
        for action in decisions(e, policy):
            k = j+e[action]
            if not j < k <= size:
                raise ValueError("Invalid reused step")
            c, p, s = dp[k]
            options.append((2-share+c, p+1, s+1))
        dp[i] = min(options) if policy.startswith("oracle-") else options[-1]
    cost, passes, skipped = dp[0]
    return dict(units=round(cost, 6), passes=passes, reused=skipped, rounds=passes+skipped)


POLICIES = ("fresh", "copy", "repair", "votes", "agreement", "rejoin", "supported",
            "oracle-copy", "oracle-repair", "oracle-mix")
SHARES = (0., .1, .15, .2, .25, .3, .4, .5)


def panel_summary(dataset):
    out = {}
    for share in SHARES:
        out[share] = {}
        for policy in POLICIES:
            runs = [solve(row["events"], share, policy) for row in dataset]
            total = {k: sum(v[k] for v in runs) for k in runs[0]}
            baseline = sum(solve(r["events"], share, "fresh")["units"] for r in dataset)
            total["vs_fresh"] = baseline / total["units"]
            out[share][policy] = total
    return out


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
    print("Verified trajectories", len(inputs), sum(len(x[2])-1 for x in inputs))
    model = target_model(path, device="cpu", disable_mmap=True)
    p, rev = resolve(args.root, "dspark")
    draft = load_model(p, "dspark", device="cpu", disable_mmap=True)
    print("Weights", TARGET, rev)
    data = []
    with (args.out / "paths.jsonl").open("x") as f:
        for key, input_ids, completion in inputs:
            tick = time.perf_counter()
            steps, hits, audit = one(model, draft, input_ids, completion)
            record = dict(prompt=key, events=steps, reference_agreement=hits, isolated=audit)
            append(f, record)
            data.append(record)
            print(key, "reference matches", hits, len(steps), "isolated", audit,
                  "elapsed", round(time.perf_counter()-tick, 2))
            print("20% example, cumulative", panel_summary(data)[.2])
    write_json(args.out / "study.json", dict(
        source=TRACE_SHA, target=TARGET, drafter=rev, panel=PANEL_SHA, cap=args.cap,
        trajectories=sha_file(args.out / "paths.jsonl"), costs=panel_summary(data)))


if __name__ == "__main__":
    main()
