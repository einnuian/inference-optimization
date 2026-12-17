"""Compare DSpine score scaling at matched output lengths and proposal depths."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .adaptive_depth import SHORT
from .anchor_inputs import baseline
from .artifacts import digest, panel, read, snapshot, source, target_model
from .discount import RULES
from .full_grid import committed, grid, live_route, proposals
from .graphdraft import GraphTree
from .grid import PASS_SHA, transfer_rows
from .math_panel import CAPACITY
from .native_panel import validate_ids
from .peers import catalog
from .pilot import append
from .quality_cases import D31
from .rivals import load_rival
from .trajectory import TRACE_SHA, references

N = 128
PARTS = 6
TRIAL = "dspine-depth-scale-v1"
DRAFTS = {15: SHORT, 31: D31}


def requests(args, path):
    mixed = list(references(args.root, path, N))+list(transfer_rows(args.transfer, path))
    _, prompts = panel(path, 30, N, device="cpu")
    if (len(mixed) != 30 or len({name for name, _, _ in mixed}) != 30
            or sum(len(y) for _, _, y in mixed) != 3147 or sum(len(y) == N for _, _, y in mixed) != 20):
        raise ValueError("Unexpected set of mixed answers")
    for (name, prompt, _), (label, x) in zip(mixed, prompts, strict=True):
        if name != label or prompt != x[0].tolist():
            raise ValueError("Changed prompt or order")
    samples = [(i, "mixed", i%10, p, y) for i, (_, p, y) in enumerate(mixed)]
    for i, (p, y) in enumerate(baseline(args.reference)):
        if len(y) <= N:
            raise ValueError("Use the 24 longer math answers")
        samples.append((i, "math", i%4, p, y[:N]))
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    for _, _, _, prompt, answer in samples:
        validate_ids(answer, N, eos)
        if not 2 <= len(answer) <= N or len(prompt)+N+32 > CAPACITY:
            raise ValueError("Incomplete continuation or excess context")
    return samples


def choose(cases, part):
    if (not 0 <= part < PARTS or [(i, key) for i, key, *_ in cases] !=
            [(i, k) for k, count in (("mixed", 30), ("math", 24)) for i in range(count)]):
        raise ValueError("All 54 development cases are required")
    return cases[part::PARTS]


def predictions(draft, h, prompt, answer, depth):
    at = proposals(draft, h, prompt, answer)
    tokens, scores = zip(*(at(j) for j in range(len(answer)-1)), strict=True)
    return grid(torch.cat(tokens), torch.cat(scores), answer, depth)


def changes(short, long):
    """Compare the first 15 positions with the visible prefix fixed."""
    if (short["scores"].shape[1] != 15 or long["scores"].shape[1] != 31
            or len(short["scores"]) != len(long["scores"])):
        raise ValueError("Expected both passes over the same history")
    left = short["candidates"]
    right = long["candidates"][:, :15]
    different = (left != right).flatten(1).any(1)
    changed = (short["scores"] != long["scores"][:, :15]).flatten(1).any(1)
    return dict(starts=len(left), shortlist=int(different.sum()),
                changed_scores_without_id_change=int((changed & ~different).sum()))


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads")
    source(args.root)
    torch.manual_seed(42)
    path = snapshot(args.root)
    rows = requests(args, path)
    samples = choose(rows, args.part)
    print("INPUTS", digest(rows), [len(x[-1]) for x in samples], flush=True)
    net = target_model(path, device="cpu", disable_mmap=True)
    weights, rev = load_rival(args.root, "dspine", net, "cpu")
    if rev != catalog()["models"]["dspine"]["revision"]:
        raise ValueError("Different frozen weights")
    drafts = {d: GraphTree(weights, "dspine", key, net, capacity=CAPACITY) for d, key in DRAFTS.items()}
    env = dict(trial=TRIAL, plan=digest(rows), mixed=[TRACE_SHA, PASS_SHA], weights=rev,
               device=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__),
               release=os.environ["REUSE_COMMIT"], job=os.environ["SLURM_JOB_ID"], threads=torch.get_num_threads())
    dest = args.out/f"part-{args.part:02}"
    dest.mkdir(parents=True, exist_ok=False)
    log = dest/"studies.jsonl"
    with log.open("x") as f:
        for i, group, band, prompt, answer in samples:
            history, teacher = committed(net, drafts, (), prompt, answer)
            tables, audit = {}, {}
            for d, draft in drafts.items():
                t = predictions(draft, history, prompt, answer, d)
                audit[str(d)] = {k: live_route(draft, history, prompt, answer, t, k) for k in RULES}
                tables[str(d)] = t
            saved = dest/f"{group}-{i:02}.pt"
            torch.save(dict(prompt=digest(prompt), answer=digest(answer), **tables), saved)
            delta = changes(tables["15"], tables["31"])
            append(f, dict(index=i, group=group, stratum=band, length=len(answer),
                           prompt=digest(prompt), answer=digest(answer), changes=delta, teacher=teacher,
                           audit=audit, sha256=sha_file(saved)))
            print("DONE", group, i, delta, flush=True)
    write_json(dest/"complete.json", dict(protocol=env, sha256=sha_file(log), count=len(samples)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "reference", "transfer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--part", type=int, required=True)
    run(p.parse_args())
