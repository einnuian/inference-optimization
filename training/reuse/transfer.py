"""Test the one-way extension on the other twenty development prompts.

Freeze the greedy Qwen answer before scoring any drafter. At each anchor we
measure progress on exactly that continuation. These counts are not timing.
The first ten development prompts and all final evaluation prompts are excluded.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, digest, panel, read, resolve, snapshot, source, target_model
from .decode import decode_head, generate
from .extension import CORE, counts, scores, visits
from .hint import predict
from .pilot import append, load_model


def additional(cases):
    if len(cases) != 30 or len({key for key, _ in cases}) != 30:
        raise ValueError("Expected 30 distinct development prompts")
    names = [key.split("/")[0] for key, _ in cases]
    if len(set(names)) != 10 or names != names[:10]*3:
        raise ValueError("Prompt sources are out of order")
    return cases[10:]


def attach(model, original, tail):
    """Protect the exact seven initial decisions, including the seventh predecessor."""
    if original.size(1) != CORE or tail.size(1) != 8:
        raise ValueError("Expected a 7 + 8 proposal")
    ids = decode_head(model, tail, original[:, -1])
    return torch.cat([original, ids], dim=1)


def probe(model, features, seq, starts, answer):
    anchor = seq[0, starts]
    core = scores(model, features, seq, starts, CORE, "open")
    original = decode_head(model, core, anchor)
    stats = {}
    def record(key, ids):
        work = counts(ids.tolist(), answer)
        path = visits(work)
        stats[key] = dict(rounds=len(path), progress=work,
                          unchanged=int((ids[:, :CORE] == original).all(-1).sum()),
                          full=sum(work[i] == ids.size(1)+1 for i in path))
    record("trained-7", original)
    record("last-15", attach(model, original, core[:, -1:].expand(-1, 8, -1)))
    del core
    for mode in ("open", "read", "stair"):
        base = scores(model, features, seq, starts, 15, mode)
        ids = decode_head(model, base, anchor)
        record(mode+"-15", ids)
        if mode in {"open", "stair"}:
            record(mode+"-protected", attach(model, original, base[:, CORE:]))
        if mode == "stair":
            record("stair-11", ids[:, :11])
            if model.markov_head is not None:
                record("stair-union", predict(model.markov_head, base, anchor))
        del base
    return stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    cases = additional(panel(path, 30, 128, device="cpu")[1])
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    target = target_model(path, device="cpu", disable_mmap=True)
    revisions, models = {}, {}
    for key in ("dspark", "dflash-deepspec"):
        ckpt, revisions[key] = resolve(args.root, key)
        models[key] = load_model(ckpt, key, device="cpu", disable_mmap=True)
    if models["dspark"].target_layer_ids != models["dflash-deepspec"].target_layer_ids:
        raise ValueError("Layer taps differ")
    print("Held-out development sources", [name for name, _ in cases])
    outputs = []
    with (args.out/"paths.jsonl").open("x") as out, (args.out/"private.jsonl").open("x") as private:
        for name, prompt in cases:
            t = time.monotonic()
            answer, _ = generate(target, prompt, None, 128, eos)
            if len(answer) < 2 or set(answer[:-1]) & eos:
                raise ValueError("Unusable reference trajectory")
            append(private, dict(prompt=name, answer=answer))
            print("Reference", name, len(answer), round(time.monotonic()-t, 2), flush=True)
            seq = torch.cat([prompt, prompt.new_tensor([answer])], 1)
            starts = torch.arange(prompt.size(1), seq.size(1)-1)
            y = target.model(input_ids=seq, output_hidden_states=True, use_cache=False)
            taps = models["dspark"].target_layer_ids
            features = torch.cat([y.hidden_states[i+1] for i in taps], dim=-1)
            del y
            checks = {}
            for key, model in models.items():
                checks[key] = probe(model, features, seq, starts, answer)
                print(name, key, {k: v["rounds"] for k, v in checks[key].items()}, flush=True)
            row = dict(prompt=name, answer_sha256=digest(answer), anchors=len(starts), methods=checks)
            outputs.append(row)
            append(out, row)
    results = {key: {k: sum(r["methods"][key][k]["rounds"] for r in outputs)
                    for k in outputs[0]["methods"][key]} for key in models}
    write_json(args.out/"study.json", dict(
        release=os.environ["REUSE_COMMIT"], panel=PANEL_SHA, target=TARGET, cap=128, drafts=revisions,
        trajectories=sha_file(args.out/"paths.jsonl"), responses=sha_file(args.out/"private.jsonl"),
        torch=str(torch.__version__), rounds=results))
    print("Verifier rounds", results)


if __name__ == "__main__":
    main()
