"""Time all candidates interleaved on a single card under the same verifier."""
from __future__ import annotations

import random
import torch

from .artifacts import digest
from .graphdraft import prepare
from .mtp_tree import BEST_TREES, EXTENDED_TREES, MTP_TREES, TREE_SHAPES
from .pilot import append, make, run_one


def node_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11")),
        ("dflash-author", ("graph-15",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-chain-shared", "graph-tree-best-shared",
                    "graph-tree-double-shared", "graph-tree-packed-shared",
                    "graph-tree-double-segments", "graph-tree-best31-shared",
                    "graph-tree-branch31-segments")),
    ]


def mtp_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", *MTP_TREES)),
        ("dflash-author", ("graph-15",)),
        ("dflash-deepspec", ("graph-7",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-double-segments")),
    ]


def depth_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", "graph-15", *EXTENDED_TREES)),
        ("dflash-author", ("graph-15",)),
        ("dflash-deepspec", ("graph-7",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-double-segments", "graph-tree-branch31-segments")),
    ]


def search_groups():
    """Time the fused search with both cache paths and equal-width controls."""
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", "graph-15", *BEST_TREES,
                    "graph-tree-d11-w15-segments", "graph-tree-d11-w31-segments",
                    "graph-tree-d15-w15-segments", "graph-tree-d15-w31-segments")),
        ("dflash-author", ("graph-15",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-double-segments", "graph-tree-branch31-segments",
                    "graph-tree-best-shared", "graph-tree-best31-shared",
                    "graph-tree-best-flex-shared", "graph-tree-best31-flex-shared")),
    ]


def vocabulary_groups():
    from .narrow import variants
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", "graph-tree-d11-w15-segments", *variants("dspark"))),
        ("dflash-author", ("graph-15",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-double-segments", *variants("dspine"))),
    ]


def history_groups(suffix_ids=None):
    from .narrow import history_variants, suffix_variants
    def choices(key):
        return history_variants(key) if suffix_ids is None else suffix_variants(key, suffix_ids)
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", *choices("dspark"))),
        ("dflash-author", ("graph-15",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", *choices("dspine"))),
    ]


def check_projections(methods, warm):
    """Confirm valid global token IDs and reset every private buffer before timing."""
    from .narrow import projection
    results = []
    for (key, policy), (target, draft) in methods.items():
        if "vocab-" not in policy:
            continue
        control, cap, rule = projection(key, policy)
        baseline_target, baseline = methods[key, control]
        if baseline_target is not target or baseline.model is not draft.model:
            raise ValueError("Projection test changed the model")
        for j, (_, prompt) in enumerate(warm):
            n = prompt.size(1)
            pos = target.all_pos[None]
            out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
            tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
            draft.begin(tokens, out, pos, n)
            block, _ = draft.propose(tokens, n)
            stats = draft.short.audit(prefill=out.logits)
            if (not torch.isin(block.ids, draft.short.last_ids).all() or stats["rows"] < cap
                    or (rule == "fixed" and stats["rows"] != cap)):
                raise ValueError("Draft used a token outside its readout")
            if key == "dspark" and control in TREE_SHAPES:
                linear = methods[key, f"graph-vocab-{rule}-{cap}"][1]
                linear.begin(tokens, out, pos, n)
                guesses, _ = linear.propose(tokens,n)
                if not torch.equal(guesses.ids, draft.refiner.grid.chain()):
                    raise ValueError("Restricted tree lost its matching chain")
            results.append(dict(key=key, policy=policy, warm=j, **stats))
    return results


def check_adapters(methods, warm):
    """Test the dense, recursive and provisional heads on the same real prefill."""
    checks = []
    for (key, policy), (target, draft) in methods.items():
        if policy not in TREE_SHAPES:
            continue
        mode, width, depth = TREE_SHAPES[policy]
        model, control = methods[key, f"graph-{depth}"]
        if model is not target or control.model is not draft.model:
            raise ValueError("The chain and tree use different weights")
        for j, (_, prompt) in enumerate(warm):
            n = prompt.size(1)
            pos = target.all_pos[None]
            out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
            tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
            for item in [control, draft]:
                item.begin(tokens, out, pos, n)
            baseline, _ = control.propose(tokens, n)
            block, _ = draft.propose(tokens, n)
            grid = draft.refiner.grid
            if (not torch.equal(block.ids, draft.refiner.tree.tokens(grid.candidates))
                    or not torch.isfinite(grid.scores).all()
                    or not (grid.candidates.diff(dim=-1) > 0).all()):
                raise ValueError("Invalid transition table or tree packing")
            control_ids = grid.chain()
            if control_ids.shape != (1, depth) or baseline.ids.shape != (1, depth):
                raise ValueError("Chain depth differs from the registered comparison")
            same = int((control_ids == baseline.ids).sum())
            if mode == "best":
                from .best import audit
                audit(draft.refiner.tree, grid.scores.float().log_softmax(-1))
            if (mode in ("recursive", "best") and same != depth) or block.ids.size(1) != width:
                raise ValueError(f"Changed recursive chain or verification width: {key} {policy}")
            checks.append(dict(key=key, policy=policy, warm=j, matched=same, total=depth))
    return checks


def segment_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11")),
        ("dflash-author", ("graph-15",)),
        ("dflash-deepspec", ("graph-7",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-chain", "graph-tree-double",
                    "graph-tree-double-shared", "graph-tree-double-segments",
                    "graph-tree-unit-segments", "graph-tree-repair-shared")),
    ]


def joint_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("fresh", "graph-7", "graph-11", "graph-15", "graph-open")),
        ("dflash-author", ("fresh", "graph-15")),
        ("dflash-deepspec", ("fresh", "graph-7")),
        ("xpress", ("fresh", "graph-512", "graph-full")),
        ("dspine", ("fresh", "graph-15", "graph-tree-chain", "graph-tree-unit",
                    "graph-tree-double")),
    ]


def order_for(methods, label, repeat):
    """Paired repeats put each method at complementary offsets in the request order."""
    names = list(methods)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate methods")
    random.Random(20261212+int(digest(label)[:8], 16)+repeat//2).shuffle(names)
    return names[::-1] if repeat % 2 else names


def register(methods, target, key, policies, model=None):
    recorded = prepare(model, key, policies, target)
    for p in policies:
        if (key, p) in methods:
            raise ValueError("Duplicate runtime")
        draft = recorded[p] if p in recorded else make(model, key, p, target)
        methods[key, p] = target, draft
    print("READY", key, policies, torch.cuda.memory_allocated(), flush=True)


def time_joint(args, methods, cases, warm, eos, timed, checks):
    """Retain the revisions and every graph across repeats. Count prefill on each call."""
    from .temperature import check_scores
    temperature_checks = check_scores(methods, warm)
    adapter_checks = check_adapters(methods, warm)
    projections = check_projections(methods, warm)
    if projections:
        print("PROJECTIONS", projections, flush=True)
    if adapter_checks:
        print("ADAPTERS", adapter_checks, flush=True)
    for (key, p), (target, draft) in methods.items():
        for label, prompt in warm:
            out = run_one(target, draft, p, prompt, min(40, args.cap), eos, True)
            append(checks, dict(key=key, policy=p, prompt=label, **out))
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(args.repeats):
        panel = reversed(cases) if repeat % 2 else cases
        for i, (label, prompt) in enumerate(panel, 1):
            for j, (key, p) in enumerate(order_for(methods, label, repeat)):
                target, draft = methods[key, p]
                r = run_one(target, draft, p, prompt, args.cap, eos)
                append(timed, dict(key=key, policy=p, prompt=label, repeat=repeat, order=j,
                                   prompt_tokens=prompt.size(1), **r))
            print("PAIRED", repeat, i, "of", len(cases), flush=True)
    return dict(joint_peak_bytes=torch.cuda.max_memory_allocated(), interleaved=True,
                adapter_checks=adapter_checks, projections=projections, temperature_checks=temperature_checks)
