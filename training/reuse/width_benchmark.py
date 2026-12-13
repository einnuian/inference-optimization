"""Price the extra verifier rows at fixed scores, weights and proposal depth."""
from __future__ import annotations

import torch

from .adaptive_depth import SHORT, LONG
from .artifacts import digest
from .best import audit
from .cache_cost import PREFIXES
from .graphdraft import LONG_SPINE, MID_SPINE, WIDE_SPINE
from .grouped_qwen import CacheQwen
from .order_check import routed_model_check, test_attention
from .temperature import SETTINGS
from .transfer_probe import DEEP
from .verify_latency import create, prepare_prefix, require_equal

SCALED = "graph-tree-best31-t20-flex-shared"
SETUPS = {SHORT: SETTINGS["dspine", SHORT], SCALED: SETTINGS["dspine", SCALED],
          LONG: MID_SPINE[LONG], DEEP: LONG_SPINE[DEEP], **WIDE_SPINE}
ARMS = ("graph-15", *SETUPS)
ROWS = (48, 64)


def check_grids(methods, warm):
    """Require identical DSpine scores across candidate counts at each depth."""
    target, chain = methods["dspine", "graph-15"]
    checks = []
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        y = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, y.logits[:, -1].argmax(-1, keepdim=True)], 1)
        seen = {}
        for name, cfg in SETUPS.items():
            model, draft = methods["dspine", name]
            if (model is not target or draft.model is not chain.model or draft.width != cfg.depth+1
                    or draft.refiner.divisor != cfg.divisor):
                raise ValueError("Different weights, decoder, depth or scores")
            draft.begin(tokens, y, pos, n)
            block, reused = draft.propose(tokens, n)
            tree = draft.refiner.tree
            cand, scores = draft.refiner.last_grid
            if (reused or cand.shape != (1, cfg.depth, 16) or scores.shape != (1, cfg.depth, 16, 16)
                    or block.ids.shape != (1, cfg.nodes) or tree.depth.max() > cfg.depth):
                raise ValueError("Changed grid, path depth or verifier size")
            audit(tree, (scores.float()/cfg.divisor).log_softmax(-1))
            require_equal(block.ids, tree.tokens(cand), "selected tokens")
            if cfg.depth in seen:
                ids, logits, small = seen[cfg.depth]
                require_equal(cand, ids, "candidate list")
                require_equal(scores, logits, "transition scores")
                if cfg.divisor == 1:
                    require_equal(block.ids[:, :small.size(1)], small, "nested paths")
            if cfg.divisor == 1:
                seen[cfg.depth] = cand.clone(), scores.clone(), block.ids.clone()
            checks.append([j, name, cfg.depth, cfg.nodes, cfg.divisor])
    return checks


def bind(methods, checks, net, warm):
    """Verify every row with serial Qwen and compare fused and separate cache writes."""
    original = methods["target", "serial"][0]
    if any(target is not original for target, _ in methods.values()):
        raise ValueError("Use one initial decoder for all controls")
    cached = create(net, CacheQwen)
    checks["wide_attention"] = []
    for width in ROWS:
        reports = test_attention(shared=True, rows=width)
        checks["wide_attention"].append([width, len(reports), min(r["exact"] for r in reports)])
        for target in (original, cached):
            target.capture_tree(k=width-1, shared=True)
    history = warm[0][1]
    drafts = {p: methods["dspine", p][1] for p in ARMS}
    checks["wide_routes"] = []
    for n in PREFIXES:
        prompt = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        prepare_prefix({"original": original, "cache": cached}, drafts, prompt)
        for width in ROWS:
            route = routed_model_check(cached, prompt, shared=True, rows=width)
            checks["wide_routes"].append(dict(prefix=n, width=width, **route))
    for key, (_, draft) in list(methods.items()):
        methods[key] = cached, draft
    checks["wide_grids"] = check_grids(methods, warm)
    validate_checks(checks)


def validate_checks(checks):
    if checks["wide_attention"] != [[w, 20, w] for w in ROWS]:
        raise ValueError("Missing per-row attention checks")
    if checks["wide_grids"] != [[j, p, c.depth, c.nodes, c.divisor]
                                for j in (0, 1) for p, c in SETUPS.items()]:
        raise ValueError("Missing or changed nested tree comparisons")
    expected = [dict(prefix=n, width=w, identical_rows=w, committed=w.bit_length(),
                     identical_next=True) for n in PREFIXES for w in ROWS]
    if checks["wide_routes"] != expected:
        raise ValueError("Missing branch or post-commit equivalence")


def check_events(name, events, length, hits):
    """Recover the entire trace, including an answer ending on a matching proposal."""
    nodes = 15 if name == "graph-15" else SETUPS[name].nodes
    depth = 15 if name == "graph-15" else SETUPS[name].depth
    total = accepted = 0
    for i, event in enumerate(events):
        if len(event) != 4 or any(type(x) is not int for x in event):
            raise ValueError("Expected four integer counts per step")
        width, h, n, reused = event
        if (width != nodes or reused or not 0 <= h <= depth or not 1 <= n <= depth+1
                or (n != h+1 and not (i == len(events)-1 and n == h))):
            raise ValueError("Invalid verifier width, path or final token")
        total += n
        accepted += h
    if total+1 != length or accepted != hits:
        raise ValueError("Inconsistent width totals")


def validate_records(records, count):
    for i in range(count):
        expected = records["target/serial"][0, i]["ids"]
        for rep in (0, 1):
            if records["target/serial"][rep, i]["ids"] != expected:
                raise ValueError("Serial answer changed")
        for name in ARMS:
            pair = records["dspine/"+name]
            for rep in (0, 1):
                r = pair[rep, i]
                events = r["verification"]
                if (r["ids"] != expected or len(events) != r["rounds"] or digest(events) != r["trace"]
                        or events != pair[0, i]["verification"]):
                    raise ValueError("Answer or verification path changed")
                check_events(name, events, len(expected), r["accepted"])
