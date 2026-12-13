"""Run the complementary memory and setup study on the eight frozen prompts."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, read, source, target_model
from .math_panel import grade, verified
from .native_panel import LIMIT, question_block, requests
from .paired import export
from .pilot import append
from .score_benchmark import CONTEXT, NAMES, STUDENTS
from .score_deploy import SIZE, block, schedule
from .score_deploy_report import summarize
from .score_replay import load
from .summarize import checked_lines

GPU = ("A6000", "L40", "L40S")


def report(folder, root, study):
    """Reconstruct inputs and verify the run on disk before opening the grader."""
    from transformers import AutoTokenizer

    note = read(folder/"complete.json")
    data = read(folder/"requests.json")
    info = note["identity"]
    if (info["gpu"] not in [GPUS[k] for k in GPU] or not info["uuid"] or not info["slurm"]
            or info["target"] != Path(data["paths"]["target"]).name
            or info["release"] != folder.parent.name
            or folder.name.split("-")[:2] != [next(k for k in GPU if GPUS[k] == info["gpu"]), str(info["slurm"])]
            or digest(data) != note["requests"] or data != requests(root, study, SIZE, "scores")
            or sha_file(folder/"checks.json") != note["checks"]):
        raise ValueError("Inconsistent allocation, source or frozen panel")
    blocks = checked_lines(folder/"blocks.jsonl", note["blocks"])
    rows = checked_lines(folder/"answers.jsonl", note["answers"])
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(root, tok, study), SIZE)
    if [r.ids for r in items] != data["inputs"] or [str(r.index) for r in items] != data["labels"]:
        raise ValueError("Grading data differ from the requests")
    return summarize(data, blocks, rows, lambda i, ids: grade(tok, ids, data["eos"], items[i].gold))


@torch.inference_mode()
def run(args):
    from .complete_math import qualification
    from .order_check import test_attention
    from .tree import TreeQwen

    source(args.root)
    info = device_info(args.gpu)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = requests(args.root, args.study, SIZE, "scores")
    path = args.root/"research-reuse-dec12"
    models, hashes, _ = load(path, path/STUDENTS, path/CONTEXT)
    if {NAMES[k]: v for k, v in hashes.items()} != data["students"]:
        raise ValueError("Unexpected weight digest")
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest/"requests.json", data)
    warm = [torch.tensor([ids], device="cuda") for ids in data["warm"]]
    cases = [torch.tensor([ids], device="cuda") for ids in data["inputs"]]
    net = target_model(Path(data["paths"]["target"]), disable_mmap=True)
    decoder = TreeQwen(net, capacity=LIMIT, fixed=True, ordered=True)
    checks = qualification(net, decoder, list(zip(("0", "1"), warm, strict=True)), False, wide=True)
    checks["attention32"] = test_attention(shared=True, rows=32)
    write_json(dest/"checks.json", checks)
    with (dest/"blocks.jsonl").open("x") as stream, (dest/"answers.jsonl").open("x") as timings:
        for rep, pos, method in schedule():
            r, rows = block(rep, pos, method, models, decoder, net, warm, cases, data)
            append(stream, r)
            for row in rows:
                append(timings, row)
            print("DEPLOY", rep, pos, r["method"], r["request_peak_bytes"], flush=True)
    write_json(dest/"complete.json", dict(identity=info, requests=digest(data),
               blocks=sha_file(dest/"blocks.jsonl"), answers=sha_file(dest/"answers.jsonl"),
               checks=sha_file(dest/"checks.json")))


def main(args):
    run(args)
    tables = report(args.out, args.root, args.study)
    files = {}
    for name, rows in tables.items():
        dest = args.out/(name+".csv")
        dest.write_text(export(rows))
        files[dest.name] = sha_file(dest)
    write_json(args.out/"scored.json", dict(source=sha_file(args.out/"complete.json"), tables=files))
    print("DEPLOYMENTS", len(tables["deployments"]), "METHODS", len(tables["summary"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=GPU, required=True)
    for key in ("root", "study", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    main(parser.parse_args())
