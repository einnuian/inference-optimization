"""Regrade the eight arithmetic questions and reconstruct both CPU schedules."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .math_panel import grade, verified
from .native_panel import question_block
from .paired import export
from .peers import catalog
from .stream_probe import MATH_INPUTS, MATH_RECORDS, PAIR_CAP, POLICIES, verify
from .summarize import checked_lines

KEYS = [("transformers", None)]+[(p, f) for p in POLICIES for f in (False, True)]
EOS = [151643, 151645]


def first_difference(a, b):
    """First unequal output position, starting at one. Zero denotes identical tokens."""
    return next((k for k, (x, y) in enumerate(zip(a, b), 1) if x != y),
                0 if len(a) == len(b) else min(len(a), len(b))+1)


def summarize(rows, grade_one, *, cap=PAIR_CAP, eos=EOS):
    totals, details = [], []
    if len(rows) != len(KEYS):
        raise ValueError("Incomplete set of CPU comparisons")
    ordinary = rows[0]["ids"]
    for j, (row, (policy, refill)) in enumerate(zip(rows, KEYS, strict=True)):
        ids = row["ids"]
        if (row["policy"] != policy or row.get("refill") is not refill or len(ids) != 8
                or any(not x or any(type(k) is not int or not 0 <= k < 151936 for k in x) for x in ids)):
            raise ValueError("Missing responses, invalid token or changed schedule")
        method = "ordinary" if refill is None else "refill" if refill else "pairs"
        key = dict(policy=policy, schedule=method)
        if refill is not None:
            record = row["details"]
            stats = verify(ids, record, cap, eos, policy, refill)
            paths = record["steps"]
            start = [s for owner, s in record["starts"]]
            end = [s+len(t) for s, t in zip(start, paths, strict=True)]
            order = row["completion_order"]
            if (any(type(i) is not int for i in order) or sorted(order) != list(range(8))
                    or [end[i] for i in order] != sorted(end)):
                raise ValueError("Request completion order changed")
        summary = []
        for i, answer in enumerate(ids):
            first = first_difference(ordinary[i], answer)
            entry = dict(**key, case=i+1, output_tokens=len(answer), grade=grade_one(i, answer),
                         same_ordinary=int(first == 0), first_difference=first, start="", checks="",
                         finish="", accepted="", wide_calls="", same_pairs="", same_decisions="")
            if refill is not None:
                entry.update(start=start[i], checks=len(paths[i]), finish=end[i],
                             accepted=sum(e[1] for e in paths[i]),
                             wide_calls=sum(e[0] == 63 for e in paths[i]))
            if refill:
                previous = rows[j-1]
                entry.update(same_pairs=int(answer == previous["ids"][i]),
                             same_decisions=int(paths[i] == previous["details"]["steps"][i]))
            summary.append(entry)
        details.extend(summary)
        def total(field):
            return sum(r[field] for r in summary)
        totals.append(dict(**key, output_tokens=total("output_tokens"),
                           correct=sum(r["grade"] == "correct" for r in summary),
                           same_ordinary=total("same_ordinary"),
                           **{k: stats[k] if refill is not None else ""
                              for k in ("checks", "calls", "shared", "solo")},
                           wide_calls=total("wide_calls") if refill is not None else "",
                           same_pairs=total("same_pairs") if refill else "",
                           same_decisions=total("same_decisions") if refill else ""))
    return totals, details


def checked(folder, root, study, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(root, tok, study), 8)
    expected = dict(release="4441c5df8a44cc2044667246e070117149df1967", teacher=TARGET,
                    dspine=catalog()["models"]["dspine"]["revision"], prompts=digest([q.ids for q in items]),
                    panel=MATH_INPUTS, answers=MATH_RECORDS, cap=PAIR_CAP, eos=EOS,
                    torch="2.9.1+cu126", threads=16)
    data = read(folder/"complete.json")
    if (read(folder/"inputs.json") != expected or data["inputs"] != sha_file(folder/"inputs.json")
            or data["methods"] != list(POLICIES)):
        raise ValueError("Mismatched questions, weights, stop tokens or execution settings")
    rows = checked_lines(folder/"records.jsonl", data["records"])
    return summarize(rows, lambda i, ids: grade(tok, ids, EOS, items[i].gold, PAIR_CAP))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "root", "study", "tokenizer"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()
    totals, answers = checked(args.folder, args.root, args.study, args.tokenizer)
    print(export(answers if args.answers else totals), end="")
