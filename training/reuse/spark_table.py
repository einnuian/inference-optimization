"""Score the lookup and ranking rules on the same DSpark proposal at every prefix."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from . import discount
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .decode import generate
from .graphdraft import GraphTree
from .history_benchmark import explicit
from .pilot import append, load_model
from .ranking_probe import CAP, DRAFTERS, Capture
from .transfer_probe import EXPECTED, candidates, limits, methods, score
from .transfer_summary import WEIGHTS, part
from .validation_sample import EXPECTED_INPUTS, EXPECTED_ROWS, sample

BOUNDS = {**limits(11), **methods(11, True)}


def routes(table, length):
    if not 1 <= length <= CAP or len(table) != length-1:
        raise ValueError("Need one advance table per prefix after prefill")
    for i, row in enumerate(table):
        if set(row) != set(BOUNDS) or any(type(x) is not int or not 1 <= x <= min(BOUNDS[k], len(table)-i)
                                          for k, x in row.items()):
            raise ValueError("Invalid step, terminal position or candidate policy")
    result = {}
    for key in BOUNDS:
        path, at = [], 0
        while at < len(table):
            step = table[at][key]
            path.append(step)
            at += step
        result[key] = path
    return result


def replay(draft, prompt, answer, hidden):
    """Advance the input by one token per pass regardless of any policy decision."""
    n = len(prompt)

    def block(lo, hi):
        return SimpleNamespace(hidden_states={i: x[:, lo:hi] for i, x in hidden.items()})

    tokens = torch.tensor([prompt+answer])
    draft.begin(tokens[:, :n+1], block(0, n), None, n)
    table = []
    for i in range(len(answer)-1):
        start = n+i
        if i:
            if draft.cursor != start-1:
                raise ValueError("Missing preceding features")
            draft.collect(block(start-1, start), 1)
        prefix = tokens[:, :start+1]
        guess, reused = draft.propose(prefix, start)
        grid = draft.refiner.grid
        lookup = candidates(grid, prefix[0].tolist())
        rank = discount.paths(grid)
        if (reused or lookup["original"] != rank["original"]
                or lookup["original"] != explicit(guess.ids, draft.refiner.tree)):
            raise ValueError("The same scores led to different original paths")
        truth = answer[i+1:]
        a, b = score(lookup, truth, 11), discount.score(rank, truth, 11)
        if a["original"] != b["original"]:
            raise ValueError("The original advance differs between implementations")
        table.append({**a, **b})
    return table


@torch.inference_mode()
def run(args):
    source(args.root)
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads")
    torch.manual_seed(42)
    path = snapshot(args.root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    old, info = part(args.earlier, args.part)
    recent, new = part(args.later, args.part)
    _, selected, prompts = sample(args.root, path)
    if ("ranking" in info or "ranking" not in new
            or digest(prompts) != EXPECTED_INPUTS or digest(selected) != EXPECTED_ROWS):
        raise ValueError("Use lookup and ranking results on the original prompts")
    model = target_model(path, device="cpu", disable_mmap=True)
    checkpoint, revision = resolve(args.root, "dspark")
    if revision != WEIGHTS["dspark"]:
        raise ValueError("Unexpected DSpark version")
    spark = load_model(checkpoint, "dspark", device="cpu", disable_mmap=True)
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out/"progress.jsonl"
    seen = []
    with output.open("x") as stream:
        for a, b in zip(old, recent, strict=True):
            i = a["index"]
            prompt = prompts[i]
            # Reset every cache allocation at the start of a conversation.
            draft = GraphTree(spark, "dspark", DRAFTERS["dspark"], model)
            capture = Capture(model, {"dspark": draft})
            answer, _ = generate(capture, torch.tensor([prompt]), None, CAP, eos)
            hidden = capture.finish(len(prompt)+len(answer)-1)
            identity = dict(index=i, prompt=digest(prompt), answer=digest(answer), length=len(answer),
                            stopped=answer[-1] in eos)
            if any(a[k] != v or b[k] != v for k, v in identity.items()):
                raise ValueError("Changed reference answer or prompt")
            table = replay(draft, prompt, answer, hidden)
            steps = routes(table, len(answer))
            append(stream, dict(**identity, advances=table))
            seen.append(identity["answer"])
            print("VERIFIED", i+1, len(table), {k: len(v) for k, v in steps.items()}, flush=True)
            del capture, draft, hidden
    if digest(seen) != EXPECTED[args.part]:
        raise ValueError("Incomplete or reordered reference set")
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET,
               dspark=revision, part=args.part, cap=CAP, prompts=EXPECTED_INPUTS, sample=EXPECTED_ROWS,
               torch=str(torch.__version__), threads=torch.get_num_threads(), answers=digest(seen),
               earlier=sha_file(args.earlier/"complete.json"), later=sha_file(args.later/"complete.json"),
               sha256=sha_file(output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "earlier", "later", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--part", required=True, choices=("even", "odd"))
    run(parser.parse_args())
