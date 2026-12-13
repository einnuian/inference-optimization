"""Reconstruct work and grades for requests sharing up to four Qwen slots."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .math_panel import grade, verified
from .native_panel import question_block, validate_ids
from .paired import export
from .peers import catalog
from .slot_decode import POLICIES, verify
from .slot_parity import validate
from .slot_probe import MATH_INPUTS, MATH_RECORDS, PAIR_CAP
from .stream_cpu import EOS, first_difference
from .summarize import checked_lines


def summarize(rows, grade_one, *, cap=PAIR_CAP, eos=EOS):
    keys = ["transformers", *POLICIES]
    if [r["policy"] for r in rows] != keys:
        raise ValueError("Incomplete or reordered CPU experiment")
    ordinary = rows[0]["ids"]
    totals, answers = [], []
    for row in rows:
        method, ids = row["policy"], row["ids"]
        if len(ids) != 8:
            raise ValueError("Require all eight responses")
        for tokens in ids:
            validate_ids(tokens, cap, eos)
        controlled = method in POLICIES
        if controlled:
            detail = row["details"]
            stats = verify(ids, detail, method, cap, eos)
            steps = detail["steps"]
            starts = detail["starts"]
            end = [s[1]+len(path) for s, path in zip(starts, steps, strict=True)]
            order = row["completion_order"]
            if (any(type(k) is not int for k in order) or sorted(order) != list(range(len(ids)))
                    or [end[k] for k in order] != sorted(end)):
                raise ValueError("Invalid completion order")
        group = []
        for i, tokens in enumerate(ids):
            first = first_difference(ordinary[i], tokens)
            entry = dict(policy=method, case=i+1, output_tokens=len(tokens), grade=grade_one(i, tokens),
                         same_ordinary=int(first == 0), first_difference=first, slot="", start="",
                         finish="", checks="", accepted="", rows="", trees15="", trees31="", trees63="")
            if controlled:
                path = steps[i]
                entry.update(slot=starts[i][0], start=starts[i][1], finish=end[i], checks=len(path),
                             accepted=sum(s[1] for s in path), rows=sum(1+s[0] for s in path))
                if method not in ("serial4", "chain4"):
                    for width in (15, 31, 63):
                        entry[f"trees{width}"] = sum(s[0] == width for s in path)
            group.append(entry)
        answers.extend(group)
        totals.append(dict(policy=method, output_tokens=sum(map(len, ids)),
                           correct=sum(r["grade"] == "correct" for r in group),
                           same_ordinary=sum(r["same_ordinary"] for r in group),
                           **{k: stats[k] if controlled else "" for k in ("checks", "calls", "drafts", "rows")},
                           **{f"active_{k+1}": stats["occupancy"][k] if controlled else "" for k in range(4)}))
    return totals, answers


def checked(folder, root, study, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(root, tok, study), 8)
    expected = dict(release="ae8fa4959dc3f197ae4ad162dc8eabf9c58f55ae", teacher=TARGET,
                    dspine=catalog()["models"]["dspine"]["revision"], prompts=digest([q.ids for q in items]),
                    panel=MATH_INPUTS, answers=MATH_RECORDS, cap=PAIR_CAP, eos=EOS,
                    torch="2.9.1+cu126", threads=16)
    data = read(folder/"complete.json")
    if (read(folder/"inputs.json") != expected or data["inputs"] != sha_file(folder/"inputs.json")
            or data["methods"] != list(POLICIES) or data["checks"] != sha_file(folder/"checks.json")):
        raise ValueError("Changed arithmetic, inputs, weights or order")
    checks = read(folder/"checks.json")
    validate(checks, fixed=False)
    rows = checked_lines(folder/"records.jsonl", data["records"])
    totals, answers = summarize(rows, lambda i, ids: grade(tok, ids, EOS, items[i].gold, PAIR_CAP))
    return dict(totals=totals, answers=answers, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "root", "study", "tokenizer"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--view", choices=("totals", "answers", "checks"), required=True)
    args = parser.parse_args()
    tables = checked(args.folder, args.root, args.study, args.tokenizer)
    print(export(tables[args.view]), end="")
