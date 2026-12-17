"""Regrade paired runs without modifying the timings or exposing the prompts."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import sha_file
from .artifacts import read
from .math_panel import grade, verified
from .native_panel import question_block
from .paired import export
from .paired_score import collect, summarize_runs

ORIGINAL = "daacc9b7e16db3fe269a1a15743036c79606ea06"
FILES = ("totals.csv", "comparisons.csv", "groups.csv")
EARLY_FIELDS = dict(throughput_ratio="speedup", throughput_ratio_first="speedup_first",
                    throughput_ratio_second="speedup_second", throughput_ratio_omit_min="omit_min",
                    throughput_ratio_omit_max="omit_max")


def original_columns(rows):
    """Reconstruct the first comparison file for a checksum and exact text check."""
    return [{EARLY_FIELDS.get(key, key): v for key, v in row.items() if key != "exact_output_speedup"}
            for row in rows]


def recheck(folder, data, grading):
    receipt = read(folder/"scored.json")
    records, runs = collect(folder, data)
    if receipt["runs"] != runs or set(receipt["scores"]) != set(FILES):
        raise ValueError("The final receipt does not cover these processes and tables")
    results = summarize_runs(records, data, grading)
    output = {}
    for file, rows in zip(FILES, results, strict=True):
        early = file == "comparisons.csv" and runs[0]["release"] == ORIGINAL
        saved = original_columns(rows) if early else rows
        path = folder/file
        if sha_file(path) != receipt["scores"][file] or path.read_text() != export(saved):
            raise ValueError("Paired score or hash differs from its recorded value")
        output[file] = export(rows)
    return output


def checked_export(folder, root, study, tok):
    data = read(folder/"requests.json")
    if data["workload"] != "gsm8k" or data["overlap"] != sha_file(study/"panel.json"):
        raise ValueError("Panel screening record changed")
    items = question_block(verified(root, tok, study), data["count"])
    if data["labels"] != [str(i.index) for i in items] or data["inputs"] != [i.ids for i in items]:
        raise ValueError("The timed questions do not match the grading key")

    def grading(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold)

    return recheck(folder, data, grading)


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    for k in ("folder", "root", "study", "tokenizer", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    files = checked_export(args.folder, args.root, args.study, tok)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, body in files.items():
        (args.out/name).write_text(body)
        print(name, sha_file(args.out/name))


if __name__ == "__main__":
    main()
