"""Measure lookup and causal depth on frozen answers, keeping 31 verifier rows.

A proposal receives only previously verified feature rows, the current
anchor and committed tokens. Match against the answer after constructing
all alternatives and let each method advance its own cursor.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from . import discount
from .adaptive_depth import LONG
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .best import reference
from .compact import CompactDraft
from .compact_probe import CHECKPOINT
from .copy_tree import accepted, alternatives, frontier
from .decode import generate
from .graphdraft import GraphTree
from .history_benchmark import explicit, load
from .math_panel import CAP as MATH_CAP
from .mtp_tree import Grid, propose
from .pilot import append, load_model
from .ranking_probe import CAP, DRAFTERS, Capture, walk
from .rivals import load_rival
from .summarize import checked_lines
from .train import DATA_SHA
from .validation_sample import SIZE, sample

DEEP = "graph-tree-best31-d31-first31-flex-shared"
DEPTH = {"compact": 7, "dspark": 11, "dspine": 15, "dspine-long": 31}
MATH_INPUTS = "47f916954c352a6589baed4936bab4f54189fd576b39f3bf9cf36b3000b92d21"
MATH_RECORDS = "9f44fd4acc8f3133bc684aa50a552a89c1b1eae2fd1e61bbfe23b8f67b8528ff"
EXPECTED = {
    "math": "8252926ec70b1a3cf24fbf442c05963e646e2fff6816fb955e62021e3b602711",
    "even": "34bac52b653a8b8339a67c111fd587b61123e143a6114324372ab878755ce019",
    "odd": "a3e5c4b99be2e0ba95c45095735cf90019bd21287981148f1e470c515f192182",
}


def limits(depth):
    """Upper bounds include one Qwen correction or bonus."""
    if depth == 31:
        return {f"d{d}-t{t}": d+1 for d in (15, 23, 31) for t in (1, 2)}
    if depth not in (7, 11, 15):
        raise ValueError("Unregistered proposal length")
    return {"original": depth+1, "suffix": depth+1, "branch": depth+1, "frontier": depth+5}


def candidates(grid, history):
    depth = grid.scores.size(1)
    if (grid.scores.shape != (1, depth, 16, 16)
            or grid.candidates.shape != (1, depth, 16) or not history):
        raise ValueError("Require the original transition grid and committed anchor")

    def ranked(d, t):
        tree = reference((grid.scores[:, :d].float()/t).log_softmax(-1), 31)
        return explicit(tree.tokens(grid.candidates), tree)

    if depth == 31:
        return {f"d{d}-t{t}": ranked(d, t) for d in (15, 23, 31) for t in (1, 2)}
    base = ranked(depth, 1)
    options = alternatives(base, history, depth)
    return {"original": base, "suffix": options["suffix"], "branch": options["branch"],
            "frontier": frontier(base, history, depth)}


def score(nodes, truth, depth):
    bounds = limits(depth)
    if not truth or set(nodes) != set(bounds):
        raise ValueError("Unpaired policy or missing reference")
    counts = {}
    for method, paths in nodes.items():
        if (len(paths) != 31 or len(set(paths)) != 31 or
                any(not p or len(p) >= bounds[method] for p in paths)):
            raise ValueError("Changed verification width or invalid depth")
        counts[method] = min(len(truth), 1+accepted(paths, truth))
    return counts


def methods(depth, ranking):
    if ranking:
        return dict.fromkeys(("chain", *discount.RULES), depth+1)
    return limits(depth)


def replay(name, draft, prompt, answer, hidden, cap, *, ranking=False):
    depth = (discount.DEPTHS if ranking else DEPTH)[name]
    bounds = methods(depth, ranking)
    compact = name == "compact"

    def block(lo, hi):
        return SimpleNamespace(hidden_states={i: x[:, lo:hi] for i, x in hidden.items()})

    n = len(prompt)
    tokens = torch.tensor([prompt+answer])
    draft.begin(tokens[:, :n+1], block(0, n), None, n)

    def advance(offset):
        start = n+offset
        if offset:
            cursor = draft.committed if compact else draft.cursor
            draft.collect(block(cursor, start), start-cursor)
        prefix = tokens[:, :start+1]
        guess, reused = draft.propose(prefix, start)
        if compact:
            grid = propose(draft.markov_head, guess.base, prefix[:, -1], "recursive")
            if not torch.equal(grid.chain(), guess.ids):
                raise ValueError("The trained chain changed")
        else:
            r = draft.refiner
            grid = r.grid if name == "dspark" else Grid(*r.last_grid)
        if reused or grid.scores.size(1) != depth:
            raise ValueError("Unexpected reuse or proposal length")
        options = discount.paths(grid) if ranking else candidates(grid, prefix[0].tolist())
        if not compact:
            key = "original" if ranking or depth < 31 else "d31-t1"
            if options[key] != explicit(guess.ids, r.tree):
                raise ValueError("The unmodified tree differs from the reference ranking")
        if ranking:
            return discount.score(options, answer[offset+1:], depth)
        return score(options, answer[offset+1:], depth)
    return walk(len(answer), advance, policies=tuple(bounds), limit=max(bounds.values()), cap=cap)


def check(row, index, prompt, cap, *, ranking=False):
    check_paths(row, index, cap, ranking=ranking)
    if row["prompt"] != digest(prompt):
        raise ValueError("Changed prompt")


def check_paths(row, index, cap, *, ranking=False):
    depths = discount.DEPTHS if ranking else DEPTH
    if (row["index"] != index or len(row["prompt"]) != 64 or len(row["answer"]) != 64
            or type(row["stopped"]) is not bool or type(row["length"]) is not int
            or not 1 <= row["length"] <= cap or row["length"] < cap and not row["stopped"]
            or set(row["paths"]) != set(depths)):
        raise ValueError("Unexpected replay input or output")
    for name, depth in depths.items():
        data = row["paths"][name]
        if set(data) != set(methods(depth, ranking)):
            raise ValueError("Incomplete intervention")
        for k, upper in methods(depth, ranking).items():
            if (sum(data[k]) != row["length"]-1 or
                    any(type(x) is not int or not 1 <= x <= upper for x in data[k])):
                raise ValueError("Inconsistent progress on the common trajectory")


def math_inputs(folder):
    data = read(folder/"requests.json")
    if digest(data) != MATH_INPUTS or data["profile"] != "cache" or data["count"] != 8:
        raise ValueError("Expected the eight recorded development questions")
    rows = checked_lines(folder/"controlled/timing.jsonl", MATH_RECORDS)
    ids = {}
    for row in rows:
        key = row["index"]
        if (row["input_digest"] != digest(data["inputs"][key])
                or row["ids"] != ids.setdefault(key, row["ids"])):
            raise ValueError("The recorded outputs differ across methods")
    return data["inputs"], ids


@torch.inference_mode()
def run(args):
    source(args.root)
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads for the replay")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    path = snapshot(args.root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    if args.part == "math":
        prompts, saved = math_inputs(args.math)
        cap, chosen = MATH_CAP, list(range(8))
        audit = {"inputs": MATH_INPUTS, "answers": MATH_RECORDS}
    else:
        summary, selected, prompts = sample(args.root, path)
        chosen = list(range(int(args.part == "odd"), SIZE, 2))
        audit = {"audit": summary, "sample": digest(selected)}
        cap, saved = CAP, {}

    net = target_model(path, device="cpu", disable_mmap=True)
    rev = {"compact": CHECKPOINT}
    spine, rev["dspine"] = load_rival(args.root, "dspine", net, "cpu")
    checkpoint, rev["dspark"] = resolve(args.root, "dspark")
    spark = load_model(checkpoint, "dspark", device="cpu", disable_mmap=True)
    ours = load(args.root)
    drafts = {"dspark": GraphTree(spark, "dspark", DRAFTERS["dspark"], net),
              "dspine": GraphTree(spine, "dspine", DRAFTERS["dspine"], net),
              "dspine-long": GraphTree(spine, "dspine", DEEP, net)}
    compact = CompactDraft(ours, net, "fresh")
    if args.ranking:
        drafts["dspine-23"] = GraphTree(spine, "dspine", LONG, net)
    meta = dict(weights=rev, part=args.part, cap=cap, data=DATA_SHA, teacher=TARGET, indices=chosen,
                inputs=digest(prompts), evidence=audit, release=os.environ["REUSE_COMMIT"],
                torch=str(torch.__version__), threads=torch.get_num_threads())
    if args.ranking:
        meta["ranking"] = list(discount.RULES)
    write_json(args.out/"inputs.json", meta)
    data = args.out/"progress.jsonl"
    cases = []
    with data.open("x") as stream:
        for index in chosen:
            prompt = prompts[index]
            if saved:
                # Recover the earlier causal features on fixed L40S outputs.
                answer = saved[index]
                raw = torch.tensor([prompt+answer[:-1]])
                result = net.model(input_ids=raw, output_hidden_states=True, use_cache=False)
                taps = Capture(net, drafts, extra_layers=ours.c.taps).rows
                hidden = {i: result.hidden_states[i] for i in taps}
                del result
            else:
                capture = Capture(net, drafts, extra_layers=ours.c.taps)
                answer, _ = generate(capture, torch.tensor([prompt]), None, cap, eos)
                hidden = capture.finish(len(prompt)+len(answer)-1)
            if not answer or set(answer[:-1]) & eos:
                raise ValueError("Invalid reference")
            paths = {k: replay(k, d, prompt, answer, hidden, cap, ranking=args.ranking)
                     for k, d in {**drafts, "compact": compact}.items()}
            row = dict(index=index, prompt=digest(prompt), length=len(answer), answer=digest(answer),
                       stopped=answer[-1] in eos, paths=paths)
            check(row, index, prompt, cap, ranking=args.ranking)
            append(stream, row)
            cases.append(row)
            print("TRANSFER", index, len(answer),
                  {k: {s: len(p) for s, p in v.items()} for k, v in paths.items()}, flush=True)
    h = sha_file(data)
    answer_hash = digest([row["answer"] for row in cases])
    if checked_lines(data, h) != cases:
        raise ValueError("Replay file changed")
    write_json(args.out/"complete.json", dict(inputs=sha_file(args.out/"inputs.json"), sha256=h,
               answers=answer_hash, same_answers=answer_hash == EXPECTED[args.part]))
    print("MATCHED TRAJECTORIES", answer_hash == EXPECTED[args.part], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("root", "out", "math"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--part", choices=tuple(EXPECTED), required=True)
    parser.add_argument("--ranking", action="store_true")
    run(parser.parse_args())
