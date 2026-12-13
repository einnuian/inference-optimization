"""Test the previously selected ranking rule on new greedy Qwen answers.

Compute each conditional table once on the union of the starts that the five
policies visit. Every policy advances its own cursor. The resulting check counts
describe replay on a common trajectory. They do not measure time.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from ..acquire_released import load_catalog
from ..native_export_contract import TARGET
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .best import reference
from .decode import generate
from .fork import Packed, progress_on_reference
from .graphdraft import GraphTree
from .grid import label
from .pilot import append, load_model
from .peers import catalog
from .rivals import load_rival
from .summarize import checked_lines
from .train import DATA_SHA
from .validation_sample import SIZE, sample
from .wide import prefix_maps

CAP = 128
POLICIES = ("shortlist", "15-t1", "15-t2", "31-t1", "31-t2")
DRAFTERS = {"dspine": "graph-tree-best31-flex-shared",
            "dspark": "graph-tree-best-d11-w31-flex-shared"}


class Capture:
    """Keep the exact Qwen layers produced while generating one token at a time."""
    def __init__(self, net, drafts, *, extra_layers=()):
        self.net = net
        taps = {i+1 for d in drafts.values() for i in d.model.target_layer_ids}
        taps.update(i+1 for i in extra_layers)
        self.rows = {i: [] for i in taps}

    def __call__(self, **kwargs):
        kwargs["output_hidden_states"] = True
        out = self.net(**kwargs)
        for i in self.rows:
            self.rows[i].append(out.hidden_states[i].clone())
        return out

    def finish(self, expected):
        hidden = {i: torch.cat(values, 1) for i, values in self.rows.items()}
        if not hidden or any(x.size(1) != expected for x in hidden.values()):
            raise ValueError("Qwen history disagrees with the answer length")
        return hidden


def steps(scores, target, left, original):
    """Count matching edges in each tree plus Qwen's next token, subject to the cap."""
    if scores.shape not in ((1, 11, 16, 16), (1, 15, 16, 16)) or not 1 <= left < CAP:
        raise ValueError("Unexpected score layout or remaining answer length")
    if target.shape != scores.shape[:2] or target.min() < -1 or target.max() > 15:
        raise ValueError("Invalid reference path")
    remaining = target.new_tensor([left])
    top = prefix_maps(scores.argmax(-1)).squeeze(-1)
    sizes = dict(shortlist=min(int((top == target).long().cumprod(1).sum())+1, left))
    for t in (1, 2):
        tree = reference((scores.float()/t).log_softmax(-1), 31)
        if t == 1 and any(not torch.equal(getattr(original, name), getattr(tree, name))
                          for name in ("lane", "depth", "visible", "parent")):
            raise ValueError("Unit-temperature policy changed")
        for n in (15, 31):
            sub = Packed(tree.lane[:, :n], tree.depth[:, :n],
                         tree.visible[:, :n, :n], tree.parent[:, :n])
            sizes[f"{n}-t{t}"] = int(progress_on_reference(sub, target, remaining).item())
    return sizes


def walk(length, advance, *, policies=POLICIES, limit=16, cap=CAP):
    """Evaluate the next unvisited start and move just the policies that reached it."""
    if (not 1 <= length <= cap <= 2048 or not 1 <= limit <= 32 or not policies
            or len(set(policies)) != len(policies)):
        raise ValueError("Invalid answer length, limit or policies")
    paths = {p: [] for p in policies}
    cursor = dict.fromkeys(policies, 0)
    while (offset := min(cursor.values())) < length-1:
        gains = advance(offset)
        if set(gains) != set(policies):
            raise ValueError("Missing policy")
        for key, gain in gains.items():
            if type(gain) is not int or not 1 <= gain <= min(limit, length-1-offset):
                raise ValueError("Invalid advance")
            if cursor[key] == offset:
                paths[key].append(gain)
                cursor[key] += gain
    return paths


def replay(draft, prompt, answer, hidden):
    n = len(prompt)
    tokens = torch.tensor([prompt+answer])
    def history(begin, end):
        return SimpleNamespace(hidden_states={i: x[:, begin:end] for i, x in hidden.items()})
    draft.begin(tokens[:, :n+1], history(0, n), None, n)
    def advance(offset):
        start = n+offset
        if offset:
            draft.collect(history(draft.cursor, start), start-draft.cursor)
        block, _ = draft.propose(tokens[:, :start+1], start)
        r = draft.refiner
        choices, scores = ((r.grid.candidates, r.grid.scores) if draft.key == "dspark" else r.last_grid)
        if not torch.equal(block.ids, r.tree.tokens(choices)) or r.divisor != 1.:
            raise ValueError("Proposal changed before scoring")
        # The reference becomes available only after emitting the entire table.
        target = label(choices[0], answer[offset+1:])[None]
        return steps(scores, target, len(answer)-1-offset, r.tree)
    return walk(len(answer), advance)


def check_cases(cases, inputs):
    if len(cases) != len(inputs):
        raise ValueError("Incomplete sample")
    for entry, question in zip(cases, inputs):
        if (entry["prompt"] != question["prompt"] or set(entry["paths"]) != set(DRAFTERS)
                or not 1 <= entry["length"] <= CAP or entry["length"] < CAP and not entry["stopped"]):
            raise ValueError("Missing draft or changed prompt")
        for model, paths in entry["paths"].items():
            if set(paths) != set(POLICIES):
                raise ValueError("Missing verification path")
            limit = 16 if model == "dspine" else 12
            for advances in paths.values():
                if (sum(advances) != entry["length"]-1 or
                        any(type(v) is not int or not 1 <= v <= limit for v in advances)):
                    raise ValueError("Path differs from answer length")


def summarize(cases, inputs):
    check_cases(cases, inputs)
    if len(inputs) != SIZE or any(len({x[k] for x in inputs}) != SIZE
                                  for k in ("group", "conversation", "prompt")):
        raise ValueError("Expected one distinct prompt per independent group")
    rng = np.random.default_rng(20261213)
    wt = rng.multinomial(SIZE, [1/SIZE]*SIZE, size=10000)
    result = {}
    for name in DRAFTERS:
        counts = {k: np.array([len(x["paths"][name][k]) for x in cases]) for k in POLICIES}
        control = counts["31-t1"]
        totals = {k: int(v.sum()) for k, v in counts.items()}
        resampled = wt @ control
        if np.any(resampled == 0):
            raise ValueError("A draw has zero verification calls")
        delta = counts["31-t2"]-control
        fraction = -100*(wt @ delta)/resampled
        lo, hi = np.quantile(fraction, [.025, .975])
        result[name] = dict(checks=totals, fewer=int((delta < 0).sum()), more=int((delta > 0).sum()),
                            ties=int((delta == 0).sum()), saved_pct=float(-100*delta.sum()/control.sum()),
                            low=float(lo), high=float(hi))
    return result


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    torch.manual_seed(42)
    path = snapshot(args.root)
    audit, selected, prompts = sample(args.root, path)
    meta = dict(sample=selected, audit=audit, teacher=TARGET, data=DATA_SHA, limit=CAP,
                release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__),
                inputs=digest(prompts), policies=list(POLICIES))
    print("SAMPLE", audit, digest(selected), meta["inputs"], flush=True)
    if args.parts:
        cases = []
        weights = {"dspine": catalog()["models"]["dspine"]["revision"],
                   "dspark": load_catalog()["models"]["dspark"]["revision"]}
        for part, folder in enumerate(args.parts):
            record = read(folder/"complete.json")
            if (record["part"] != part or read(folder/"inputs.json") != meta
                    or record["inputs"] != sha_file(folder/"inputs.json") or record["weights"] != weights
                    or record["threads"] != 16):
                raise ValueError("Different source revision, sampling plan or teacher")
            rows = checked_lines(folder/"progress.jsonl", record["sha256"])
            check_cases(rows, selected[part::2])
            cases.append(rows)
        merged = [item for pair in zip(*cases, strict=True) for item in pair]
        totals = summarize(merged, selected)
        write_json(args.out/"summary.json", dict(inputs=digest(meta), totals=totals,
                   parts=[sha_file(p/"complete.json") for p in args.parts],
                   tokens=sum(x["length"] for x in merged)))
        print("PAIRED", totals, flush=True)
        return
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads for both parts")
    write_json(args.out/"inputs.json", meta)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    net = target_model(path, device="cpu", disable_mmap=True)
    drafts, revisions = {}, {}
    for key, policy in DRAFTERS.items():
        if key == "dspine":
            model, revisions[key] = load_rival(args.root, key, net, "cpu")
        else:
            checkpoint, revisions[key] = resolve(args.root, key)
            model = load_model(checkpoint, key, device="cpu", disable_mmap=True)
        drafts[key] = GraphTree(model, key, policy, net)
    rows = []
    data = args.out/"progress.jsonl"
    with data.open("x") as stream:
        for i in range(args.part, SIZE, 2):
            capture = Capture(net, drafts)
            answer, _ = generate(capture, torch.tensor([prompts[i]]), None, CAP, eos)
            if (not answer or any(t in eos for t in answer[:-1])
                    or answer[-1] not in eos and len(answer) != CAP):
                raise ValueError("Invalid greedy answer")
            hidden = capture.finish(len(prompts[i])+len(answer)-1)
            paths = {k: replay(d, prompts[i], answer, hidden) for k, d in drafts.items()}
            row = dict(prompt=selected[i]["prompt"], answer=digest(answer), length=len(answer),
                       stopped=answer[-1] in eos, paths=paths)
            check_cases([row], [selected[i]])
            append(stream, row)
            rows.append(row)
            print("FROZEN CASE", i, len(answer), flush=True)
    check_cases(rows, selected[args.part::2])
    write_json(args.out/"complete.json", dict(part=args.part, sha256=sha_file(data), weights=revisions,
                                               threads=torch.get_num_threads(),
                                               inputs=sha_file(args.out/"inputs.json")))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--part", type=int, choices=(0, 1))
    stage.add_argument("--parts", type=Path, nargs=2)
    run(p.parse_args())


if __name__ == "__main__":
    main()
