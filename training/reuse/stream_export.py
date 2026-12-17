"""Reproduce queue grades and separate admission effects from changed responses."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from ..qualify_released import PROMPTS
from .artifacts import panel, read
from .math_panel import CAP, grade, tokenize, verified
from .native_panel import MIXED, question_block
from .paired import export
from .paired_decode import POLICIES
from .peers import catalog
from .queue_tail import tail_rows
from .stream_benchmark import indices
from .stream_score import collect, summarize

FILES = ("totals.csv", "comparisons.csv", "queues.csv", "answers.csv")


def changes(records, count):
    """Match events within one queue order, repeat, policy and question."""
    for policy in POLICIES:
        for (rep, direction), a in records["pairs/"+policy].items():
            b = records["refill/"+policy][rep, direction]
            for j, i in enumerate(indices(count, direction)):
                first, second = a["details"], b["details"]
                p, r = first["steps"][j], second["steps"][j]
                yield dict(policy=policy, repeat=rep, direction=direction,
                           arrival=j+1, case=i+1,
                           same_output=int(a["ids"][j] == b["ids"][j]),
                           same_decisions=int(p == r),
                           pairs_start=first["starts"][j][1], refill_start=second["starts"][j][1],
                           pairs_checks=len(p), refill_checks=len(r),
                           pairs_finish=a["finishes"][j], refill_finish=b["finishes"][j])


# These pairs distinguish occupancy from width and the final use of spare rows.
CONTRASTS = (("chain4", "serial4"), ("tree4", "chain4"), ("two31", "one63"),
             ("two15", "two31"), ("four15", "two15"), ("four15", "two31"),
             ("four15", "tree4"), ("four_expand", "four15"), ("four_expand", "two31"))


PROJECTIONS = (("chain4", "serial4"), ("tree4", "chain4"), ("separate", "tree4"),
               ("individual", "separate"), ("shared", "separate"),
               ("shared", "individual"), ("shared", "tree4"), ("shared", "chain4"))


def allocations(records, count, contrasts=None):
    """Compare controlled methods at a common host endpoint for each answer."""
    for method, reference in (CONTRASTS if contrasts is None else contrasts):
        for (rep, direction), a in records["slots/"+method].items():
            b = records["slots/"+reference][rep, direction]
            for j, i in enumerate(indices(count, direction)):
                first, second = a["details"], b["details"]
                p, r = first["steps"][j], second["steps"][j]
                yield dict(method=method, reference=reference, repeat=rep, direction=direction,
                           arrival=j+1, case=i+1,
                           same_output=int(a["ids"][j] == b["ids"][j]),
                           same_decisions=int(p == r),
                           start=first["starts"][j][1], reference_start=second["starts"][j][1],
                           checks=len(p), reference_checks=len(r),
                           rows=sum(x[0]+1 for x in p), reference_rows=sum(x[0]+1 for x in r),
                           finish=a["finishes"][j], reference_finish=b["finishes"][j])


def recheck(folder, data, grading):
    receipt = read(folder/"scored.json")
    records, runs = collect(folder, data)
    if receipt["runs"] != runs or set(receipt["scores"]) != set(FILES):
        raise ValueError("Unexpected process ledger or score coverage")
    output = {}
    for name, rows in zip(FILES, summarize(records, data, grading), strict=True):
        path = folder/name
        if sha_file(path) != receipt["scores"][name] or path.read_text() != export(rows):
            raise ValueError(f"Recomputed table or checksum differs for {name}")
        output[name] = export(rows)
    if data.get("grouped"):
        output["allocations.csv"] = export(list(allocations(records, data["count"], PROJECTIONS)))
        info, = [r["projections"] for r in runs if r["method"] == "controlled"]
        output["projection-checks.csv"] = export(info["arithmetic"])
        output["capture.csv"] = export([dict(method=k, **info[k]) for k in ("individual", "shared")])
        return output
    if data["active_limit"] == 4:
        output["allocations.csv"] = export(list(allocations(records, data["count"])))
    else:
        output["admission.csv"] = export(list(changes(records, data["count"])))
    output["tail.csv"] = export(list(tail_rows(records, data["active_limit"])))
    return output


def checked_export(folder, root, study, tokenizer):
    data = read(folder/"requests.json")
    d = catalog()["models"]["dspine"]["revision"]
    if ({k: Path(v).name for k, v in data["paths"].items()} != dict(target=TARGET, dspine=d)
            or data["eos"] != [151643, 151645]):
        raise ValueError("Unexpected weights or Qwen stop tokens")
    if data["count"] == MIXED:
        warm, cases = panel(tokenizer, MIXED, 128, device="cpu")
        if (data["cap"] != 128 or data["workload"] != "mixed" or data["overlap"] is not None
                or data["warm"] != [x[0].tolist() for _, x in warm]
                or data["inputs"] != [x[0].tolist() for _, x in cases]
                or data["labels"] != [k for k, _ in cases]):
            raise ValueError("Mixed prompts or warmup changed")
        return recheck(folder, data, None)

    from transformers import AutoTokenizer
    if (data["count"] != 8 or data["workload"] != "gsm8k" or data["cap"] != CAP
            or data["overlap"] != sha_file(study/"panel.json")):
        raise ValueError("Arithmetic set, stopping limit or screening record changed")
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(root, tok, study), data["count"])
    if (data["labels"] != [str(x.index) for x in items] or data["inputs"] != [x.ids for x in items]
            or data["warm"] != [tokenize(tok, text) for text in PROMPTS]):
        raise ValueError("Arithmetic questions or warmup changed")

    def grading(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold, CAP)

    return recheck(folder, data, grading)


def main():
    parser = argparse.ArgumentParser()
    for k in ("folder", "root", "study", "tokenizer", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    files = checked_export(args.folder, args.root, args.study, args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, body in files.items():
        (args.out/name).write_text(body)
        print(name, sha_file(args.out/name))


if __name__ == "__main__":
    main()
