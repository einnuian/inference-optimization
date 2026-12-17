"""Change only the history update schedule at the first divergent DSpark prefix."""
from __future__ import annotations

import argparse
from itertools import accumulate
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from . import discount
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .decode import generate
from .graphdraft import GraphTree
from .history_benchmark import explicit
from .paired import export
from .pilot import load_model
from .ranking_probe import CAP, DRAFTERS, Capture
from .transfer_probe import candidates
from .transfer_summary import WEIGHTS, part
from .validation_sample import sample

EARLIER = "29fff00a096c8d18cc64b2342dc0fcdce6a7855f5c41c138025b2ccf8d721fc2"
LATER = "561174aecf2a453e94c38e732a55fb7dd8ef71ee03a4005cb34bd8948eac8905"


def schedules(first, second):
    a, b = first["original"], second["original"]
    if a == b or sum(a) != sum(b):
        raise ValueError("Need different full paths on one answer")
    j = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    end = sum(a[:j])

    def visits(data):
        if any(sum(x) != sum(a) or any(type(y) is not int or y < 1 for y in x)
               for x in data.values()):
            raise ValueError("Incomplete or nonpositive advances")
        return sorted({k for x in data.values() for k in accumulate(x, initial=0) if k <= end})

    old, new = visits(first), visits(second)
    result = {"lookup": old, "ranking": new, "single": list(accumulate(a[:j], initial=0))}
    if end > 0 and end-1 in new and end-1 not in old:
        result.update(lookup_one_more=old[:-1]+[end-1, end], ranking_one_less=new[:-2]+[end])
    result["lookup_repeat"] = old
    return j, result


def saved(earlier, later):
    if sha_file(earlier/"complete.json") != EARLIER or sha_file(later/"complete.json") != LATER:
        raise ValueError("Need the two original even-index receipts")
    old, new = [part(d, "even")[0] for d in (earlier, later)]
    changes = []
    for a, b in zip(old, new, strict=True):
        if any(a[k] != b[k] for k in ("index", "prompt", "answer", "length", "stopped")):
            raise ValueError("Different reference answer")
        if a["paths"]["dspark"]["original"] != b["paths"]["dspark"]["original"]:
            changes.append((a, b))
    (a, b), = changes
    i, visits = schedules(a["paths"]["dspark"], b["paths"]["dspark"])
    expected = [r["paths"]["dspark"]["original"][i] for r in (a, b)]
    return a, visits, expected


def trace(draft, prompt, answer, hidden, visits):
    def block(lo, hi):
        return SimpleNamespace(hidden_states={i: x[:, lo:hi] for i, x in hidden.items()})
    n = len(prompt)
    ids = torch.tensor([prompt+answer])
    draft.begin(ids[:, :n+1], block(0, n), None, n)
    for offset in visits:
        at = n+offset
        if offset:
            draft.collect(block(draft.cursor, at), at-draft.cursor)
        proposal, reused = draft.propose(ids[:, :at+1], at)
        if reused or draft.cursor != at:
            raise ValueError("Unregistered reuse or missing catch-up")
    grid = draft.refiner.grid
    tree = explicit(proposal.ids, draft.refiner.tree)
    old = candidates(grid, ids[0, :at+1].tolist())["original"]
    new = discount.paths(grid)
    if tree != old or old != new["original"]:
        raise ValueError("Tree ranking changed for identical input scores")
    scores = discount.score(new, answer[offset+1:], 11)
    bank = [x[:, :, :at].clone() for layer in draft.bank for x in layer]
    return scores, tree, grid, bank


def differences(before, after):
    changes = rows = 0
    largest = 0.
    for x, y in zip(before, after, strict=True):
        if x.shape != y.shape or x.ndim != 4 or not torch.isfinite(y).all():
            raise ValueError("Expected finite key and value tensors at identical positions")
        mismatch = x != y
        changes += int(mismatch.sum())
        rows += int(mismatch.any(dim=(0, 1, 3)).sum())
        largest = max(largest, float((x.float()-y.float()).abs().max()))
    return dict(cache_elements=changes, cache_rows=rows, max_abs=largest)


@torch.inference_mode()
def run(args):
    source(args.root)
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads as in the original study")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    path = snapshot(args.root)
    reference, visits, expected = saved(args.earlier, args.later)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    prompt = sample(args.root, path)[2][reference["index"]]
    model = target_model(path, device="cpu", disable_mmap=True)
    checkpoint, revision = resolve(args.root, "dspark")
    if revision != WEIGHTS["dspark"] or digest(prompt) != reference["prompt"]:
        raise ValueError("Changed weights or prompt")
    spark = load_model(checkpoint, "dspark", device="cpu", disable_mmap=True)

    def draft():
        return GraphTree(spark, "dspark", DRAFTERS["dspark"], model)

    capture = Capture(model, {"dspark": draft()})
    answer, _ = generate(capture, torch.tensor([prompt]), None, CAP, eos)
    hidden = capture.finish(len(prompt)+len(answer)-1)
    if digest(answer) != reference["answer"]:
        raise ValueError("Changed Qwen output")
    table = []
    for name, route in visits.items():
        gains, tree, grid, bank = trace(draft(), prompt, answer, hidden, route)
        if not table:
            original, tokens, values, first = bank, grid.candidates.clone(), grid.scores.clone(), tree
        row = dict(schedule=name, calls=len(route), prior=route[-2], offset=route[-1], **gains,
                   **differences(original, bank),
                   changed_ids=int((grid.candidates != tokens).sum()),
                   changed_scores=int((grid.scores != values).sum()),
                   changed_paths=len(set(first)-set(tree)))
        table.append(row)
        print("OBSERVED", row, flush=True)
    if table[-1]["original"] != table[0]["original"] or any(
            table[-1][k] for k in ("changed_ids", "changed_scores", "cache_elements", "changed_paths")):
        raise ValueError("Repeating the lookup schedule changed its result")
    file = args.out/"history.csv"
    file.write_text(export(table))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], teacher=path.name,
               weights=revision, case=reference["index"]+1, answer=reference["answer"],
               earlier=EARLIER, later=LATER, visits=visits, previous=expected,
               torch=str(torch.__version__), threads=torch.get_num_threads(), sha256=sha_file(file)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "earlier", "later", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    run(p.parse_args())
