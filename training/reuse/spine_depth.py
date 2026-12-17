"""Replay longer causal DSpine drafts on the thirty exposed Qwen answers.

Use two independent caches for the original and wider forward passes. Compare
the same wide pass with its output cut at several depths. A tree always has
31 candidate nodes. Only Qwen's saved output supplies the labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, digest, snapshot, source, target_model
from .best import reference
from .extension import visits
from .fork import progress_on_reference
from .grid import PASS_SHA, TableReader, label, transfer_rows
from .peers import catalog
from .pilot import append
from .rivals import RivalDraft, load_rival
from .trajectory import TRACE_SHA, references
from .wide import prefix_maps


def advances(scores, labels, remaining, depth):
    """Compare a greedy path with two rankings using the same available depths."""
    n = len(remaining)
    if (depth not in (15, 23, 31) or scores.shape not in ((n, 15, 16, 16), (n, 31, 16, 16))
            or scores.size(1) < depth or labels.shape != scores.shape[:2] or n == 0
            or labels.min() < -1 or labels.max() > 15 or remaining.min() < 1):
        raise ValueError("Invalid DSpine scores, labels or truncation")
    x, y = scores[:, :depth], labels[:, :depth]
    lanes = prefix_maps(x.argmax(-1)).squeeze(-1)
    accepted = (lanes == y).long().cumprod(1).sum(1)
    gains = {"chain": torch.minimum(remaining, accepted+1).tolist()}
    for divisor in (1, 2):
        tree = reference((x.float()/divisor).log_softmax(-1), 31)
        gain = progress_on_reference(tree, y, remaining)
        if (gain > depth+1).any() or (tree.depth > depth).any():
            raise ValueError("Exceeded the number of available positions")
        gains[f"tree-t{divisor}"] = gain.tolist()
    return gains


def extension_limit(advances, extra):
    """Grant an oracle a free tail of any length up to extra on complete matches.

    A full 15-token match can advance 16 positions after the correction or
    bonus. Keep every original step fixed elsewhere. The dynamic program lets
    the oracle stop early to reach a better next start.
    """
    n = len(advances)
    if type(extra) is not int or extra < 0 or not n:
        raise ValueError("Expected nonnegative extension and a nonempty trajectory")
    calls = [0]*(n+1)
    for i in range(n-1, -1, -1):
        gain = advances[i]
        if type(gain) is not int or not 1 <= gain <= min(16, n-i):
            raise ValueError("Invalid baseline advance")
        start = i+gain
        stop = min(start+extra, n) if gain == 16 else start
        calls[i] = 1+min(calls[start:stop+1])
    return calls[0]


def compare(data, baseline, candidate):
    a, b = data[baseline], data[candidate]
    if len(a) != len(b):
        raise ValueError("Different answer lengths")
    before, after = visits(a), visits(b)
    same = sorted(set(before).intersection(after))
    return dict(original=len(before), extended=len(after), shared=len(same),
                gains=sum(b[i] > a[i] for i in same), losses=sum(b[i] < a[i] for i in same),
                beyond=sum(b[i] > 16 for i in after),
                from_full=sum(b[i] > a[i] == 16 for i in same))


def describe(data):
    metrics = {}
    for mode in ("chain", "tree-t1", "tree-t2"):
        a, b, c, d = [data[f"{key}/{mode}"] for key in ("original", "cut15", "cut23", "full31")]
        if not len(a) == len(b) == len(c) == len(d):
            raise ValueError("Mismatched trajectories")
        metrics[mode] = dict(checks=[len(visits(y)) for y in (a, b, c, d)],
                             eligible=sum(a[i] == 16 and i+16 < len(a) for i in visits(a)),
                             oracle=[extension_limit(a, extra) for extra in (8, 16)])
        for left, right in (("original", "cut15"), ("cut15", "cut23"), ("cut15", "full31")):
            metrics[mode][left+"-"+right] = compare(data, left+"/"+mode, right+"/"+mode)
    return metrics


def replay(net, components, prompt, answer):
    from transformers import DynamicCache
    tokens = torch.tensor([prompt+answer])
    if not prompt or not 2 <= len(answer) <= 128:
        raise ValueError("Expected a trajectory from the development sample")
    pos = torch.arange(tokens.size(1)+32)[None]
    output = net.model(input_ids=tokens, output_hidden_states=True, use_cache=False)
    model, bridge = components
    features = torch.cat([output.hidden_states[i+1] for i in model.target_layer_ids], dim=-1)
    del output
    paths, block = {}, {}
    remaining = torch.arange(len(answer)-1, 0, -1)
    for depth in (15, 31):
        reader = TableReader(bridge)
        draft = RivalDraft((model, reader), "dspine", "fresh", net, replay_depth=depth)
        cache = DynamicCache()
        scores, targets, choices, ids = [], [], [], []
        for offset in range(len(answer)-1):
            start = len(prompt)+offset
            cursor = cache.get_seq_length()
            # Features through start-1 and the current anchor are the only inputs.
            guess, _ = draft.predict(tokens[:, :start+1], start, features[:, cursor:start], cache, pos)
            if cache.get_seq_length() != start or guess.size(1) != depth:
                raise ValueError("Draft cache leaked uncommitted positions")
            ids.append(guess[0])
            scores.append(reader.scores)
            choices.append(reader.candidates)
            targets.append(label(reader.candidates, answer[offset+1:]))
        scores, targets = torch.stack(scores), torch.stack(targets)
        ids, choices = torch.stack(ids), torch.stack(choices)
        lanes = prefix_maps(scores.argmax(-1))
        if not torch.equal(ids, choices.gather(2, lanes).squeeze(-1)):
            raise ValueError("Conditional chain differs from the DSpine output")
        block[depth] = ids, choices, scores
        limits = [("original", 15)] if depth == 15 else [("cut15", 15), ("cut23", 23), ("full31", 31)]
        for name, width in limits:
            for mode, gains in advances(scores, targets, remaining, width).items():
                paths[f"{name}/{mode}"] = gains
    same = {}
    for name, base, extended in zip(("greedy", "shortlist", "scores"), block[15], block[31]):
        same[name] = int((base == extended[:, :15]).flatten(1).all(-1).sum())
    return dict(answer=digest(answer), anchors=len(answer)-1, equal=same,
                advances=paths, metrics=describe(paths))


@torch.inference_mode()
def run(args):
    source(args.root)
    path = snapshot(args.root)
    cases = list(transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128))
    if len(cases) != (20 if args.transfer else 10) or len({x[0] for x in cases}) != len(cases):
        raise ValueError("Incomplete set of development answers")
    args.out.mkdir(parents=True, exist_ok=False)
    net = target_model(path, device="cpu", disable_mmap=True)
    components, revision = load_rival(args.root, "dspine", net, "cpu")
    if revision != catalog()["models"]["dspine"]["revision"]:
        raise ValueError("Different DSpine weights")
    f = args.out/"paths.jsonl"
    with f.open("x") as stream:
        for tag, prompt, answer in cases:
            row = replay(net, components, prompt, answer)
            append(stream, dict(prompt=tag, **row))
            print("DEPTH", tag, row["anchors"], row["equal"],
                  {k: v["checks"] for k, v in row["metrics"].items()}, flush=True)
    write_json(args.out/"complete.json", dict(teacher=TARGET, drafter=revision,
               panel=PANEL_SHA, reference=PASS_SHA if args.transfer else TRACE_SHA,
               count=len(cases), threads=torch.get_num_threads(), torch=str(torch.__version__),
               sha256=sha_file(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--transfer", type=Path)
    run(p.parse_args())
