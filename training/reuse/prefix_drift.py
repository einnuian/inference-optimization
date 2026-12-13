"""Measure numerical drift between two ways of obtaining the same confirmed history."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import read, snapshot, target_model
from .compact import CompactDraft, Config
from .copy_tree import accepted
from .diagnostic import hit_length, read_compact
from .fold_probe import proposal
from .paired import export
from .retrieval_benchmark import PILOT, checkpoint
from .rounding import platform
from .score_context import COUNTS, examples, panels
from .score_replay import BASES, CONTEXT_RELEASE
from .train import check_data


def difference(a, b):
    if (a.shape != b.shape or a.ndim != 2 or not a.numel() or a.dtype != b.dtype
            or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
        raise ValueError("Require aligned finite tensors")
    delta = a.double()-b.double()
    scale = a.double().square().sum().item()
    return dict(size=a.numel(), changed=int(delta.count_nonzero()),
                max_abs=float(delta.abs().max()), squared=float(delta.square().sum()), energy=scale)


def guard(teacher, prefix, previous, *, cfg=Config()):
    """Cross input length with cache use, then replace every later token at fixed shape."""
    context = prefix[:-1]
    if (context.ndim != 1 or not len(context) or previous.ndim != 1 or not len(previous)
            or not torch.equal(prefix[-1:], previous[:1])):
        raise ValueError("Need an aligned anchor")
    def evaluate(tail, cache):
        tokens = torch.cat((context, tail))
        y = teacher.model(input_ids=tokens[None], use_cache=cache, output_hidden_states=True)
        end = len(context)
        return [y.hidden_states[i+1][0, max(0, end-cfg.window):end].clone() for i in cfg.taps]
    empty = previous[:0]
    return dict(short=evaluate(empty, False), short_cache=evaluate(empty, True),
                long=evaluate(previous, False), long_cache=evaluate(previous, True),
                replaced=evaluate((previous+1) % cfg.vocab, True))


def propose(draft, features, first):
    memory = draft.model.memory(features)
    x = draft.model(memory, first.new_tensor([len(memory)]), draft.embed(first))
    return proposal(draft, draft.head(x), first)


def compare(left, right, gold):
    (a, first), (b, second) = left, right
    if len(a) != 7 or len(b) != 7 or len(first) != 31 or len(second) != 31:
        raise ValueError("Unexpected chain or tree size")
    return dict(first_same=int(a[0] == b[0]), chain_same=int(a == b),
                positions_same=sum(x == y for x, y in zip(a, b, strict=True)),
                paths_same=len(set(first) & set(second)), ordered_same=int(first == second),
                old_chain=hit_length(a, gold), new_chain=hit_length(b, gold),
                old_tree=accepted(first, gold), new_tree=accepted(second, gold))


def contrast(checked, panel, i, name, left, right, *, layers=Config().taps):
    if len(left) != len(layers) or len(right) != len(layers):
        raise ValueError("Tap set changed")
    for layer, a, b in zip(layers, left, right, strict=True):
        checked.append(dict(panel=panel, case=i, pair=name, layer=layer, **difference(a, b)))


@torch.inference_mode()
def run(args, validation):
    args.out.mkdir(parents=True, exist_ok=False)
    if read(args.contexts/"contexts.json")["release"] != CONTEXT_RELEASE:
        raise ValueError("Wrong recomputed panel")
    samples = panels(args.contexts, args.features, validation)
    originals = examples(args.features, validation)
    net = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    drafts, hashes = {}, {}
    for k in BASES:
        path, name, sha = checkpoint(args.root/"research-reuse-dec12", PILOT, k)
        actual, m, hashes[k] = read_compact(path)
        if (actual, hashes[k]) != (name, sha):
            raise ValueError("Changed model")
        drafts[k] = CompactDraft(m, net, "fresh")
    checks, decisions = [], []
    for panel, rows in samples.items():
        for i, (states, token, gold) in enumerate(rows, 1):
            prefix, frame, label = next(originals)
            if (not torch.equal(token, prefix[-1:]) or panel != label["panel"]
                    or gold.tolist() != list(frame["greedy"])):
                raise ValueError("Changed anchor or reference")
            old, short = frame["memory"], states[:-1]
            contrast(checks, panel, i, "saved", old, short)
            for key, draft in drafts.items():
                a = propose(draft, old, token)
                b = propose(draft, short, token)
                decisions.append(dict(panel=panel, case=i, method=key, eligible=len(gold),
                                      **compare(a, b, gold.tolist())))
            # Use a deterministic eighth of each panel for the five additional
            # teacher calls. The full replay above uses all 384 cases.
            if i % 8 == 1:
                group = guard(net, prefix, frame["previous"])
                group.update(old=old, recorded=short)
                for a, b in (("old", "long_cache"), ("recorded", "short"),
                             ("long", "short"), ("long_cache", "short_cache"),
                             ("short_cache", "short"), ("long_cache", "long"),
                             ("long_cache", "replaced")):
                    contrast(checks, panel, i, a+"-to-"+b, group[a], group[b])
            if i % 16 == 0:
                print("DRIFT", panel, i, flush=True)
    if (len(checks) != 3*(384+7*48) or len(decisions) != len(BASES)*sum(COUNTS.values())
            or next(originals, None) is not None):
        raise ValueError("Incomplete feature comparisons")
    files = {}
    for tag, values in (("comparisons.csv", checks), ("predictions.csv", decisions)):
        p = args.out/tag
        p.write_text(export(values))
        files[tag] = sha_file(p)
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], models=hashes,
               platform=platform(), files=files, teacher=TARGET, original=sha_file(args.features/"complete.json"),
               contexts=sha_file(args.contexts/"contexts.json")))
    print("VERIFIED", len(checks), len(decisions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "features", "contexts", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Expected the 16-thread CPU collection")
    data = args.root/"data/local-round1"
    with (closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as tr,
          closing(RegeneratedRows(data/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(data, tr, valid)
        run(args, valid)
