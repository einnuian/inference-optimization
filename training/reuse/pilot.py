"""Single-GPU pilot with one shared Qwen and one verifier for every method."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import torch

from ..candidate_retention import write_json, sha_file
from .artifacts import (PANEL_SHA, device_info, digest, panel, read, resolve, snapshot,
                        source, target_model)
from .decode import EagleDraft, ParallelDraft, generate


# Never combine a historical response file with a new allocation.
GROUPS = (
    ("target", ("serial", "block-control")),
    ("dspark", ("fresh", "copy", "repair", "supported", "agreement", "rejoin")),
    ("dflash-deepspec", ("fresh",)),
    ("local-dspark", ("fresh",)),
    ("local-dflash", ("fresh",)),
    ("eagle3", ("fresh",)),
)


def replay(events, ids, eos, cap):
    """Independently reconstruct the accepted sequence, including partial final blocks."""
    out = ids[:1]
    previous = None
    for k, a, n, reused, guesses, truth in events:
        if out[-1] in eos or len(out) == cap or k != len(guesses) or k+1 != len(truth):
            raise AssertionError("Trace continues after termination or has invalid shapes")
        if reused and (not previous or previous[3] or previous[0] - previous[2] != k):
            raise AssertionError("Reused rows do not follow the original rejected slot")
        before = len(out)
        matches = 0
        for idx, tok in enumerate(truth):
            out.append(tok)
            correct = idx < k and tok == guesses[idx]
            matches += int(correct)
            if not correct or tok in eos or len(out) == cap:
                break
        if len(out) - before != n or matches != a:
            raise AssertionError("Trace accounting error")
        previous = (k, a, n, reused)
    if out != ids or (len(out) < cap and ids[-1] not in eos):
        raise AssertionError("Trace differs from visible tokens")


def run_one(model, draft, policy, tokens, cap, eos, audit=False):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    if hasattr(draft, "generate_tree"):
        ids, events = draft.generate_tree(model, tokens, cap, eos, audit=audit)
    else:
        ids, events = generate(model, tokens, draft, cap, eos, audit=audit,
                               shape_control=7 if policy == "block-control" else 0)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    if len(ids) > cap or (len(ids) < cap and ids[-1] not in eos) or set(ids[:-1]) & eos:
        raise ValueError("Invalid EOS or length")
    if draft is not None:
        if len(ids) != 1 + sum(e[2] for e in events):
            raise AssertionError("Undercounted target calls")
        if audit:
            if hasattr(draft, "generate_tree"):
                from .tree import audit_tree
                audit_tree(events, ids, eos, cap)
            else:
                replay(events, ids, eos, cap)
    return dict(seconds=elapsed, ids=ids, count=len(ids), events=events,
                rounds=len(events) if draft is not None else len(ids)-1,
                reused=sum(e[3] for e in events), accepted=sum(e[1] for e in events))


def load_model(path, key, device="cuda", **kwargs):
    if key == "eagle3":
        from deepspec.modeling.eagle3.qwen3 import Qwen3Eagle3Model as Model
    else:
        from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel as Model
    model, info = Model.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                        local_files_only=True, output_loading_info=True, **kwargs)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"{key} failed to load all tensors: {info}")
    if key != "eagle3" and (model.block_size != 7 or (model.markov_head is None) != ("dflash" in key)):
        raise ValueError("Unexpected draft configuration")
    return model.eval().requires_grad_(False).to(device)


def make(model, key, policy, target=None):
    if key == "dspine" and policy.startswith("tree-"):
        from .tree import TreeDraft
        return TreeDraft(model, policy, target)
    if key in {"xpress", "dspine"}:
        from .rivals import RivalDraft
        return RivalDraft(model, key, policy, target)
    if key == "peagle":
        from .peagle import PEagleDraft
        if policy not in {"fresh", "causal-15"}:
            raise ValueError(policy)
        return PEagleDraft(model, 7 if policy == "fresh" else 15)
    if key == "dflash-author":
        from .wide import AuthorDraft
        return AuthorDraft(model, target)
    if key in {"dspark", "dflash-deepspec"} and "-" in policy:
        from .wide import WideDraft
        return WideDraft(model, policy, getattr(target, "latency", None))
    if key in {"compact", "compact-uniform", "compact-extra"}:
        from .compact import CompactDraft
        return CompactDraft(model, target, policy)
    if key == "target":
        return None
    if key == "eagle3":
        return EagleDraft(model)
    return ParallelDraft(model, policy)


def append(stream, value):
    stream.write(json.dumps(value, separators=(",", ":"))+"\n")
    stream.flush()


def time_group(args, target, key, policies, cases, warm, eos, results, checks, model):
    prepared = {}
    if any(p.startswith("graph-") for p in policies):
        from .graphdraft import prepare
        prepared = prepare(model, key, policies, target)

    def draft_for(policy):
        if policy in prepared:
            return prepared[policy]
        return make(model, key, policy, target)

    # Counterbalance every policy inside each prompt and reverse on repeat.
    for policy in policies:
        for label, prompt in warm:
            out = run_one(target, draft_for(policy), policy, prompt, min(40, args.cap), eos, True)
            append(checks, dict(key=key, policy=policy, prompt=label, **out))
    for rep in range(args.repeats):
        for label, prompt in (cases if rep % 2 == 0 else reversed(cases)):
            order = list(policies)
            random.Random(42+int(digest(label)[:8], 16)).shuffle(order)
            if rep % 2:
                order.reverse()
            for position, policy in enumerate(order):
                row = run_one(target, draft_for(policy), policy, prompt, args.cap, eos)
                append(results, dict(key=key, policy=policy, prompt=label, repeat=rep,
                                     order=position, prompt_tokens=prompt.size(1), **row))
        print("TIMED", key, rep, len(cases), "prompts", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", choices=["A6000", "L40", "L40S"], required=True)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    if not 8 <= args.cap <= 2048 or not 1 <= args.repeats <= 8:
        raise ValueError("Invalid limits")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    source(args.root)
    identity = device_info(args.gpu)
    identity.update(panel=PANEL_SHA, count=args.count, cap=args.cap, repeats=args.repeats,
                    groups=GROUPS, mode="greedy-bf16-sdpa", scope="development")
    print("RUNTIME", identity, flush=True)
    path = snapshot(args.root)
    eos = set(read(path / "generation_config.json")["eos_token_id"])
    warm, cases = panel(path, args.count, args.cap)
    target = target_model(path)
    weights = {}
    errors = {}
    write_json(args.out / "identity.json", identity)
    with (args.out / "results.jsonl").open("x") as results, (args.out / "audits.jsonl").open("x") as checks:
        for key, policies in GROUPS:
            model = None
            try:
                if key != "target":
                    ckpt, revision = resolve(args.root, key)
                    weights[key] = revision
                    model = load_model(ckpt, key)
                torch.cuda.reset_peak_memory_stats()
                time_group(args, target, key, policies, cases, warm, eos, results, checks, model)
                print("PEAK", key, torch.cuda.max_memory_allocated(), flush=True)
            except Exception as exc:
                # Preserve independent comparisons when a particular loader fails.
                # The receipt stays incomplete and the launcher exits nonzero.
                import traceback
                traceback.print_exc()
                errors[key] = repr(exc)
                if key == "target":
                    raise
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
        for label, prompt in cases:
            row = run_one(target, None, "serial", prompt, args.cap, eos)
            append(checks, dict(key="target", policy="end-control", prompt=label, **row))
    write_json(args.out / "receipt.json", dict(weights=weights, errors=errors,
               status="incomplete" if errors else "measured",
               results_sha256=sha_file(args.out / "results.jsonl"),
               checks_sha256=sha_file(args.out / "audits.jsonl")))
    if errors:
        raise SystemExit(f"Incomplete comparisons: {errors}")


if __name__ == "__main__":
    main()
