"""Publish paired GSM8K measurements with the source and output text removed."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import sha_file
from .artifacts import read
from .math_panel import grade, verified
from .native_panel import question_block
from .native_score import collect, draws, order_effect, pairs, reference, summary
from .paired import export


def table(records, data, job, result):
    """Preserve each native decoder's serial control and the repeated question."""
    out = []
    for i, label in enumerate(data["labels"]):
        for rep in (0, 1):
            for name, answers in records.items():
                row = answers[rep, i]
                ids = row["ids"]
                baseline = reference(name)
                control = records[baseline][rep, i]["ids"]
                same = ids == control
                out.append(dict(job=job, question=int(label)+1, repeat=rep, method=name,
                                order=row["order"], output_tokens=len(ids), seconds=row["seconds"],
                                stopped=int(ids[-1] in data["eos"]), grade=result(i, ids),
                                reference=baseline, exact=int(same),
                                verifier_steps="" if name.endswith("/target") else row["rounds"],
                                accepted=row["accepted"]))
    return out


def verified_results(folder, root, study, tok):
    """Rebuild the published comparisons and retain full precision for downstream analyses."""
    data, scored = read(folder/"requests.json"), read(folder/"scored.json")
    if data["workload"] != "gsm8k" or data["overlap"] != sha_file(study/"panel.json"):
        raise ValueError("Expected the frozen math questions and their original screening record")
    items = question_block(verified(root, tok, study), data["count"])
    if data["labels"] != [str(t.index) for t in items] or data["inputs"] != [t.ids for t in items]:
        raise ValueError("Changed questions or labels")
    records, runs = collect(folder, data)
    if scored["runs"] != runs:
        raise ValueError("Different hardware or software in the score receipt")

    def result(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold)

    totals, measures = summary(records, data, result)
    comparisons = pairs(measures, draws(len(items)), True)
    tables = {"totals.csv": totals, "comparisons.csv": comparisons}
    if data.get("mirrored"):
        tables["order.csv"] = order_effect(records, data)
    if set(scored["scores"]) != set(tables):
        raise ValueError("Incomplete set of reported results")
    for file, rows in tables.items():
        if (sha_file(folder/file) != scored["scores"][file] or
                (folder/file).read_text() != export(rows)):
            raise ValueError("Reported scores differ from the raw measurements")
    return data, runs, totals, records, result


def checked_export(folder, root, study, tok):
    data, runs, _, records, result = verified_results(folder, root, study, tok)
    job = next(iter(runs.values()))["slurm"]
    return export(table(records, data, job, result))


if __name__ == "__main__":
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    for option in ("root", "study", "folder", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()
    path = read(args.folder/"requests.json")["paths"]["target"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    result = checked_export(args.folder, args.root, args.study, tok)
    with args.out.open("x") as stream:
        stream.write(result)
