"""Keep the verified tree size fixed across DSpine depths and score scales."""
from __future__ import annotations

import re

import torch

from .best import audit
from .cache_cost import PREFIXES
from .graphdraft import LONG_SPINE, MID_SPINE
from .grouped_qwen import CacheQwen
from .temperature import SETTINGS
from .verify_latency import create, prepare_prefix, require_equal
from .verify_requests import POLICIES

ARMS = (*POLICIES[1:], *MID_SPINE, *LONG_SPINE)
TREES = {p: SETTINGS["dspine", p] for p in POLICIES[2:]} | MID_SPINE | LONG_SPINE


def features(policy):
    arm = TREES[policy]
    return (31 if policy in LONG_SPINE else arm.depth), arm.depth, arm.divisor


def grid_checks(methods, warm):
    """Audit the exact grid, ranking and visible ancestors before timing."""
    target, chain = methods["dspine", "graph-15"]
    rows = []
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        y = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, y.logits[:, -1].argmax(-1, keepdim=True)], 1)
        tables = {}
        for policy in TREES:
            width, depth, scale = features(policy)
            model, draft = methods["dspine", policy]
            if (model is not target or draft.model is not chain.model or draft.width != width+1
                    or draft.refiner.divisor != scale):
                raise ValueError("Changed decoder, checkpoint, draft width or score divisor")
            draft.begin(tokens, y, pos, n)
            block, _ = draft.propose(tokens, n)
            candidates, logits = draft.refiner.last_grid
            tree = draft.refiner.tree
            if (candidates.shape != (1, width, 16) or logits.shape != (1, width, 16, 16)
                    or block.ids.shape != (1, 31) or tree.depth.max() > depth):
                raise ValueError("Wrong DSpine grid or search limits")
            if width in tables:
                require_equal(candidates, tables[width][0], "shortlist within a width")
                require_equal(logits, tables[width][1], "raw scores within a width")
            else:
                tables[width] = candidates.clone(), logits.clone()
            audit(tree, (logits[:, :depth].float()/scale).log_softmax(-1))
            require_equal(block.ids, tree.tokens(candidates), "extracted candidates")
            rows.append(dict(prompt=j, policy=policy, computed=width, depth=depth, divisor=scale))
    return rows


def bind(methods, checks, net, warm):
    """Qualify fused cache writes against standard Qwen, then time the fused path."""
    original = methods["target", "serial"][0]
    if any(target is not original for target, _ in methods.values()):
        raise ValueError("Use a single controlled target")
    cached = create(net, CacheQwen)
    drafts = {p: methods["dspine", p][1] for p in ARMS}
    history = warm[0][1]
    checks["depth_prefixes"] = []
    for n in PREFIXES:
        prompt = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        prepare_prefix({"original": original, "cache": cached}, drafts, prompt)
        checks["depth_prefixes"].append(n)
    for key, (_, draft) in list(methods.items()):
        methods[key] = cached, draft
    checks["depth_grids"] = grid_checks(methods, warm)
    validate_checks(checks)


def validate_checks(checks):
    expected = {(j, policy) for j in (0, 1) for policy in TREES}
    for row in checks["depth_grids"]:
        pair = row["prompt"], row["policy"]
        if (pair not in expected or
                (row["computed"], row["depth"], row["divisor"]) != features(pair[1])):
            raise ValueError("Depth warmup differs from registered settings")
        expected.remove(pair)
    if expected or checks["depth_prefixes"] != list(PREFIXES):
        raise ValueError("Missing warmup or fused cache equivalence test")


def validate_records(records, count):
    for i in range(count):
        answer = records["target/serial"][0, i]["ids"]
        for method in ("target/serial", *("dspine/"+p for p in ARMS)):
            policy = method.split("/")[1]
            depth = TREES[policy].depth if policy in TREES else (15 if policy == "graph-15" else 0)
            original = None
            for rep in (0, 1):
                row = records[method][rep, i]
                if (row["ids"] != answer or not re.fullmatch("[0-9a-f]{64}", row.get("trace", ""))
                        or row["accepted"] > depth*row["rounds"]):
                    raise ValueError("Changed Qwen answer, missing trace or excessive accepted depth")
                signature = row["rounds"], row["accepted"], row["trace"]
                if original is not None and original != signature:
                    raise ValueError("Repeated method changed its path")
                original = signature
