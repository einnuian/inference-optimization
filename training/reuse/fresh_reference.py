"""Generate a second greedy continuation without caching or loading later tokens."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .paired import export
from .pilot import append
from .rounding import platform
from .score_context import COUNTS, examples
from .selection import FEATURES
from .train import check_data

EOS = [151643, 151645]


def continuation(teacher, prefix, limit, eos):
    """Every pass ends at the previous token. Only generated IDs extend the input."""
    if prefix.ndim != 1 or len(prefix) < 2 or not 1 <= limit <= 7:
        raise ValueError("Expect confirmed history, anchor and a one to seven token horizon")
    current = prefix[None]
    generated, scores = [], []
    for _ in range(limit):
        result = teacher.model(input_ids=current, use_cache=False)
        value = teacher.get_output_embeddings()(result.last_hidden_state[:, -1:])[0, 0]
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite Qwen logits")
        token = int(value.argmax())
        generated.append(token)
        scores.append(value)
        if token in eos:
            break
        current = torch.cat((current, current.new_tensor([[token]])), dim=1)
    return generated, scores


def assess(saved, fresh, scores, limit, eos):
    """Compare decisions only at identical prefixes, through the first disagreement."""
    if not scores or len(scores) != len(fresh):
        raise ValueError("Unpaired Qwen choices")
    vocab = len(scores[0])
    for seq in (saved, fresh):
        if (not 1 <= len(seq) <= limit or (len(seq) < limit and seq[-1] not in eos)
                or any(v in eos for v in seq[:-1])
                or any(type(v) is not int or not 0 <= v < vocab for v in seq)):
            raise ValueError("Invalid token, stop or length")
    if any(int(row.argmax()) != tok for row, tok in zip(scores, fresh, strict=True)):
        raise ValueError("Stored choice differs from greedy generation")
    matched = next((j for j, (x, y) in enumerate(zip(saved, fresh)) if x != y),
                   min(len(saved), len(fresh)))
    mismatch = saved != fresh
    if mismatch and matched == min(len(saved), len(fresh)):
        raise ValueError("A shorter common prefix must have a different stopping choice")
    margin = ""
    if mismatch:
        z = scores[matched].float()
        margin = float(z[fresh[matched]]-z[saved[matched]])
    return dict(saved_length=len(saved), fresh_length=len(fresh), first_same=int(matched > 0),
                all_same=int(not mismatch), matching=matched, comparable=matched+int(mismatch),
                first_difference=(matched+1 if mismatch else 0), score_margin=margin)


@torch.inference_mode()
def run(args, rows):
    args.out.mkdir(parents=True, exist_ok=False)
    path = snapshot(args.root)
    eos = read(path/"generation_config.json")["eos_token_id"]
    if sorted(eos) != EOS or sha_file(args.features/"complete.json") != FEATURES:
        raise ValueError("Changed teacher or evaluation windows")
    net = target_model(path, device="cpu", disable_mmap=True)
    answers = args.out/"references.jsonl"
    totals = dict.fromkeys(COUNTS, 0)
    public = []
    with answers.open("x") as stream:
        for prefix, frame, label in examples(args.features, rows):
            group = label["panel"]
            totals[group] += 1
            limit = label["recorded"]
            # Keep both labels private. Publish only matched-position counts and margins.
            fresh, values = continuation(net, prefix, limit, eos)
            old = list(frame["greedy"])
            evidence = assess(old, fresh, values, limit, eos)
            record = dict(panel=group, case=totals[group], horizon=limit)
            public.append({**record, **evidence})
            append(stream, dict(**record, prefix=digest(prefix.tolist()), id=label["id"],
                                saved=old, fresh=fresh, stats=evidence))
            if totals[group] % 8 == 0:
                print("REFERENCE", group, totals[group], sum(r["all_same"] for r in public), flush=True)
    if totals != COUNTS:
        raise ValueError("Missing reference cases")
    report = args.out/"agreement.csv"
    report.write_text(export(public))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET,
               original=FEATURES, platform=platform(), counts=totals, eos=EOS,
               references=sha_file(answers), agreement=sha_file(report)))
    print("VERIFIED", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "features", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Use the original thread count")
    data = args.root/"data/local-round1"
    with (closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as tr,
          closing(RegeneratedRows(data/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(data, tr, valid)
        run(args, valid)
