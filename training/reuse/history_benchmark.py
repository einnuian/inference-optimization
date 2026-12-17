"""Benchmark the original trained drafter, best-first trees and history insertion."""
from __future__ import annotations

import torch

from .compact import CompactDraft
from .compact_graph import CapturedCompact, CapturedTree
from .compact_probe import CHECKPOINT
from .copy_tree import alternatives
from .diagnostic import read_compact
from .history_graph import HistoryGraph, rewrite
from .mtp_tree import MarkovTree

MODEL_PATH = "training/adcd65113cab0e5d2965c3a8cb53231b0b829254/A6000-prefix-2304/last.pt"
ORIGINAL = "graph-tree-recursive-15-segments"
RULES = {f"graph-tree-best-d7-w{width}{rule}-flex-shared": (width, rule)
         for width in (15, 31) for rule in ("", "-suffix", "-branch")}
METHODS = ("native", "fresh", "graph-7", ORIGINAL, *RULES)


def load(root):
    name, model, h = read_compact(root/"research-reuse-dec12"/MODEL_PATH)
    if h != CHECKPOINT or name != "prefix-2304":
        raise ValueError("Use the same fixed checkpoint as the CPU comparisons")
    return model


def explicit(ids, layout):
    """Rebuild each node independently and check the mask against its parents."""
    result = [()]
    parents, depth, visible = layout.parent[0].tolist(), layout.depth[0].tolist(), layout.visible[0].tolist()
    for j, token in enumerate(ids[0].tolist(), 1):
        p = parents[j-1]
        if not 0 <= p < j:
            raise ValueError("Parent must precede child")
        path = result[p]+(token,)
        result.append(path)
        ancestors = [False]*len(parents)
        k = j
        while k:
            ancestors[k-1] = True
            k = parents[k-1]
        if depth[j-1] != len(path) or visible[j-1] != ancestors:
            raise ValueError("Incorrect logical position or attention mask")
    if len(set(result)) != len(result):
        raise ValueError("Repeated path")
    return tuple(result[1:])


def methods_for(model, decoder, net, *, capture, policies=METHODS):
    methods = {}
    for p in policies:
        target = net if p == "native" else decoder
        if p in ("native", "fresh"):
            d = CompactDraft(model, target, "fresh")
        elif p == "graph-7":
            d = CapturedCompact(model, target, p)
        elif p == ORIGINAL:
            d = CapturedTree(model, target, p)
        else:
            width, rule = RULES[p]
            d = CapturedTree(model, target, ORIGINAL)
            d.refiner, d.policy = MarkovTree("best", width), p
        if p.startswith("graph-") and capture:
            d.capture()
        if p in RULES and RULES[p][1]:
            branch = RULES[p][1] == "-branch"
            if capture:
                d.rewrite_tree = HistoryGraph(d, target.capacity, 7, branch)
            else:
                def eager(prefix, ids, tree, branch=branch):
                    return rewrite(prefix, ids.new_tensor([len(prefix)]), ids, tree, 7, branch)
                d.rewrite_tree = eager
        methods["compact", p] = target, d
    return methods


def checks(methods, warm, rules=RULES):
    """Check each real tree and force a continuation that the original search omitted."""
    records = []
    target, control = methods["compact", "graph-7"]
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
        baselines = {}
        for p, (width, rule) in rules.items():
            model, draft = methods["compact", p]
            if model is not target or draft.model is not control.model:
                raise ValueError("Expected the original model and verifier")
            draft.begin(tokens, out, pos, n)
            block, _ = draft.propose(tokens, n)
            tree = draft.refiner.tree
            raw = explicit(block.ids, tree)
            if not rule:
                baselines[width] = raw
                continue
            if raw != baselines[width]:
                raise ValueError("History treatment changed the underlying ranking")
            # Select a token absent at the root. Keep all synthetic checks out of timing.
            unused = [i for i in range(width+5) if (i,) not in raw][:5]
            witness = tokens.new_tensor([*unused, unused[0]])
            changed = []
            for prefix in (tokens[0], witness, tokens[0, :1], tokens[0]):
                ids, layout = draft.rewrite_tree(prefix, block.ids, tree)
                actual = explicit(ids, layout)
                expected = alternatives(raw, prefix.tolist())[rule[1:]]
                if actual != expected:
                    raise ValueError("History rewrite differs from the explicit tree")
                changed.append(len(set(actual)-set(raw)))
            if not changed[1] or changed[2] or changed[0] != changed[3]:
                raise ValueError("Failed substitution or stale prefix")
            records.append(dict(policy=p, warm=j, changes=changed))
    validate(records, rules)
    return records


def validate(records, rules=RULES):
    expected = {(p, i) for p, (_, rule) in rules.items() if rule for i in (0, 1)}
    for row in records:
        key = row["policy"], row["warm"]
        if key not in expected:
            raise ValueError("Unexpected history check")
        expected.remove(key)
        a, b, c, d = row["changes"]
        if not (0 <= a <= 4 and 1 <= b <= 4 and c == 0 and a == d):
            raise ValueError("Incorrect number of displaced candidates")
    if expected:
        raise ValueError("Missing history comparison")
