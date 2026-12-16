"""Compare short and complete replays on the same 24 frozen math answers.

Qwen consumes the recorded tokens one at a time. The drafter sees only
committed hidden states and the current anchor. Replaying each ranking on
its own schedule checks whether changing draft boundaries changes the grid.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, source, target_model
from .best import reference
from .committed_grid import labels, one_prefix
from .compact import CompactDraft
from .cpu_quality import FROZEN
from .diagnostic import read_compact
from .discount import RULES, rankings
from .extension import visits
from .fork import progress_on_reference
from .graphdraft import GraphTree
from .grid import label
from .math_panel import CAPACITY
from .native_panel import validate_ids
from .pilot import append
from .quality_cases import D31, SERIAL, study
from .ranking_probe import Capture
from .rivals import load_rival
from .verified_arms import location

PROTOCOL = "math-continuation-v1"
SHARDS = 6
KEY = "matched-4608"


def streams(data):
    if digest(data) != FROZEN:
        raise ValueError("Unexpected development study")
    result = []
    for i, prompt in enumerate(data["inputs"]):
        answer = data["original"][str(i)][SERIAL]
        validate_ids(answer, data["cap"], data["eos"])
        if len(answer) <= 128 or answer[-1] not in data["eos"] or len(prompt)+len(answer)+32 > CAPACITY:
            raise ValueError("Expected a complete math response beyond the short horizon")
        result.append((prompt, answer))
    if len(result) != 24 or sum(len(a) for _, a in result) != 7581:
        raise ValueError("Missing math trajectories")
    return result


def teacher(net, spine, compact, prompt, answer):
    """Hold labels fixed and count departures of the CPU argmax from the GPU output."""
    return committed(net, {"spine": spine}, compact.model.c.taps, prompt, answer)


def committed(net, drafts, taps, prompt, answer):
    """Keep the union of target layers needed by all drafters in a comparison."""
    from transformers import DynamicCache
    cache = DynamicCache()
    capture = Capture(net, drafts, extra_layers=taps)
    choices = []
    for j in range(len(answer)):
        x = torch.tensor([prompt if not j else [answer[j-1]]])
        logits = capture(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        if cache.get_seq_length() != len(prompt)+j or not torch.isfinite(logits).all():
            raise ValueError("Invalid teacher-forced history")
        choices.append(int(logits.argmax()))
    hidden = capture.finish(len(prompt)+len(answer)-1)
    changes = [i for i, (a, b) in enumerate(zip(answer, choices, strict=True)) if a != b]
    return hidden, dict(choices=digest(choices), departures=changes)


def grid(ids, scores, answer, depth):
    n = len(answer)-1
    if (not n or ids.shape != (n, depth, 16) or scores.shape != (n, depth, 16, 16)
            or ids.dtype != torch.long or (ids < 0).any() or not torch.isfinite(scores).all()
            or (ids.sort(-1).values.diff(dim=-1) == 0).any()):
        raise ValueError("Incomplete transition scores or repeated candidates")
    return dict(candidates=ids, scores=scores, target=labels(ids, answer))


def truncate(table, length):
    """Erase target labels outside the horizon. Keep the original candidate scores."""
    if not 2 <= length <= len(table["target"])+1:
        raise ValueError("Invalid answer length")
    n = length-1
    out = {k: x[:n] for k, x in table.items()}
    d = out["target"].size(1)
    out["target"] = out["target"].masked_fill(
        torch.arange(n)[:, None]+torch.arange(d)[None, :] >= n, -1)
    return out


def compact_grid(draft, hidden, prompt, answer):
    history = torch.stack([hidden[i+1][0] for i in draft.model.c.taps])
    if history.size(1) != len(prompt)+len(answer)-1:
        raise ValueError("Missing states for Compact")
    proposals = [one_prefix(draft, history[:, :len(prompt)+i], torch.tensor([a]))
                 for i, a in enumerate(answer[:-1])]
    return grid(torch.cat([x.candidates for x in proposals]),
                torch.cat([x.scores for x in proposals]), answer, draft.model.c.slots)


def proposals(draft, hidden, prompt, answer):
    """Advance from one requested anchor to the next, maintaining the draft cache."""
    n = len(prompt)
    if not n or len(answer) < 2 or any(x.size(1) != n+len(answer)-1 for x in hidden.values()):
        raise ValueError("Invalid frozen trajectory")
    def block(lo, hi):
        return SimpleNamespace(hidden_states={k: x[:, lo:hi] for k, x in hidden.items()})
    cursor = None
    def at(i):
        nonlocal cursor
        if not 0 <= i < len(answer)-1:
            raise ValueError("Anchor outside the answer")
        j = n+i
        tokens = torch.tensor([prompt+answer[:i+1]])
        if cursor is None:
            if i:
                raise ValueError("Every replay starts at the first generated token")
            draft.begin(tokens, block(0, n), None, n)
        else:
            if cursor != draft.cursor or not 1 <= j-cursor <= draft.window:
                raise ValueError("The draft cache missed a committed prefix")
            draft.collect(block(cursor, j), j-cursor)
        result, reused = draft.propose(tokens, j)
        cand, scores = draft.refiner.last_grid
        if reused or draft.cursor != j or not torch.equal(result.ids, draft.refiner.tree.tokens(cand)):
            raise ValueError("Inconsistent DSpine search")
        cursor = j
        return cand.clone(), scores.clone()
    return at


def spine_grid(draft, hidden, prompt, answer):
    at = proposals(draft, hidden, prompt, answer)
    ids, scores = zip(*(at(i) for i in range(len(answer)-1)), strict=True)
    return grid(torch.cat(ids), torch.cat(scores), answer, 31)


def live_route(draft, hidden, prompt, answer, table, rule):
    """Check recomputed DSpine calls on the route selected by this ranking."""
    t = len(answer)-1
    at = proposals(draft, hidden, prompt, answer)
    packed = reference(rankings(table["scores"])[rule], 31)
    expected = progress_on_reference(packed, table["target"], torch.arange(t, 0, -1))
    tokens = packed.tokens(table["candidates"])
    stats = Counter()
    route = []
    i = 0
    while i < t:
        candidates, scores = at(i)
        now = reference(rankings(scores)[rule], 31)
        actual = label(candidates[0], answer[i+1:])[None]
        advance = int(progress_on_reference(now, actual, torch.tensor([t-i]))[0])
        stats.update(scores=int(not torch.equal(scores[0], table["scores"][i])),
                     candidates=int(not torch.equal(candidates[0], table["candidates"][i])),
                     trees=int(not (torch.equal(now.tokens(candidates)[0], tokens[i]) and
                                    torch.equal(now.parent[0], packed.parent[i]))),
                     advances=int(advance != int(expected[i])))
        route.append(i)
        i += advance
    static = visits(expected.tolist())
    return dict(calls=len(route), table_calls=len(static), same_route=route == static, differences=dict(stats))


@torch.inference_mode()
def run(args):
    source(args.root)
    torch.manual_seed(42)
    data = study(args)
    rows = streams(data)
    path, name, checksum = location(args, KEY)
    actual, model, sha = read_compact(path)
    if (actual, sha) != (name, checksum):
        raise ValueError("Unexpected Compact weights")
    net = target_model(data["paths"]["target"], device="cpu", disable_mmap=True)
    weights, revision = load_rival(args.root, "dspine", net, "cpu")
    if Path(data["paths"]["dspine"]).name != revision:
        raise ValueError("Unexpected DSpine weights")
    spine = GraphTree(weights, "dspine", D31, net, capacity=CAPACITY)
    compact = CompactDraft(model, net, "fresh")
    environment = dict(protocol=PROTOCOL, study=FROZEN, compact=sha, spine=revision,
                       torch=str(torch.__version__), cpu=torch.backends.cpu.get_cpu_capability(),
                       threads=torch.get_num_threads(), release=os.environ["REUSE_COMMIT"])
    indexes = list(range(args.shard, len(rows), SHARDS))
    if len(indexes) != 4:
        raise ValueError("Unexpected chunk size")
    folder = args.out/f"part-{args.shard:02}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder/"tables.jsonl"
    done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    for i, row in zip(indexes[:len(done)], done, strict=True):
        prompt, answer = rows[i]
        if (row["index"] != i or row["environment"] != environment or row["prompt"] != digest(prompt)
                or row["answer"] != digest(answer) or sha_file(folder/f"{i:02}.pt") != row["sha256"]):
            raise ValueError("Invalid partial run")
    print("READY", indexes, len(done), environment, flush=True)
    with log.open("a") as stream:
        for i in indexes[len(done):]:
            prompt, answer = rows[i]
            start = time.monotonic()
            hidden, audit = teacher(net, spine, compact, prompt, answer)
            print("TEACHER", i, len(answer), len(audit["departures"]), flush=True)
            a = spine_grid(spine, hidden, prompt, answer)
            b = compact_grid(compact, hidden, prompt, answer)
            audit["routes"] = {r: live_route(spine, hidden, prompt, answer, a, r) for r in RULES}
            dest = folder/f"{i:02}.pt"
            part = dest.with_suffix(".partial")
            torch.save(dict(prompt=digest(prompt), answer=digest(answer), spine=a, compact=b), part)
            part.replace(dest)
            append(stream, dict(index=i, prompt=digest(prompt), answer=digest(answer), length=len(answer),
                                environment=environment, audit=audit, sha256=sha_file(dest)))
            print("FINISH", i, round(time.monotonic()-start, 2), audit["routes"], flush=True)
    write_json(folder/"complete.json", dict(indices=indexes, sha256=sha_file(log), environment=environment))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "study", "match", "reference", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    run(p.parse_args())


if __name__ == "__main__":
    main()
