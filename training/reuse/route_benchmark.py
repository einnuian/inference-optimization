"""Time a causal choice between true DSpine passes at 15 and 23 positions."""
from __future__ import annotations

import re
from types import SimpleNamespace

import torch

from .adaptive_depth import AdaptiveDepth, LONG, POLICY, SHORT, schedule
from .artifacts import digest
from .best import audit
from .cache_cost import PREFIXES
from .grouped_qwen import CacheQwen
from .transfer_probe import DEEP
from .verify_latency import create, prepare_prefix, require_equal

FIXED = ("graph-15", SHORT, LONG, DEEP, "graph-tree-best31-t20-flex-shared")
FORCED = (16, 24, 1, 15, 16, 16, 3, 1)


def check_switch(policy, controls, tokens, hidden, start):
    """Compare the shared bank with an independent copy on each shape change.

    Use real causal Qwen states. Force several transitions and a full length
    step to reach paths that a particular warmup prompt might never visit.
    """
    if (tokens.size(1) < start+sum(FORCED)+1 or not 1 <= start
            or policy.large.bank is not policy.small.bank
            or any(g.model is not policy.model or g.bank is policy.large.bank
                   for g in controls.values())):
        raise ValueError("Expected enough history, shared weights and independent control banks")

    def chunk(lo, end):
        rows = {i+1: hidden[i+1][:, lo:end] for i in policy.model.target_layer_ids}
        return SimpleNamespace(hidden_states=rows)

    for g in (controls[15], policy):
        g.begin(tokens[:, :start+1], chunk(0, start), None, start)
    previous = controls[15]
    cursor = start
    for j, depth in enumerate(schedule(FORCED)):
        live = controls[depth]
        if j:
            if live is not previous:
                for a, b in zip(live.bank, previous.bank, strict=True):
                    for dest, source in zip(a, b, strict=True):
                        dest[:, :, :cursor].copy_(source[:, :, :cursor])
                live.cursor = cursor
                live.slices = []
            size = FORCED[j-1]
            for g in (live, policy):
                g.collect(chunk(cursor, cursor+size), size)
            cursor += size
        x = tokens[:, :cursor+1]
        reference = live.propose(x, cursor)[0]
        proposal = policy.propose(x, cursor)[0]
        if policy.depths[-1] != depth or policy.cursor != cursor:
            raise ValueError("Incorrect depth or skipped context")
        require_equal(reference.ids, proposal.ids, "switched proposals")
        for a, b in zip(live.refiner.last_grid, policy.refiner.last_grid, strict=True):
            require_equal(a, b, "switched scores and candidates")
        cand, grid = policy.refiner.last_grid
        if grid.shape != (1, depth, 16, 16):
            raise ValueError("Computed the wrong depth")
        tree = policy.refiner.tree
        audit(tree, grid.float().log_softmax(-1))
        require_equal(proposal.ids, tree.tokens(cand), "switched tree")
        previous = live
    return list(policy.depths)


def bind(methods, checks, net, warm):
    original = methods["target", "serial"][0]
    if any(model is not original for model, _ in methods.values()):
        raise ValueError("All controls require the same decoder")
    cached = create(net, CacheQwen)
    drafts = {p: methods["dspine", p][1] for p in FIXED}
    base = drafts[SHORT]
    adaptive = AdaptiveDepth((base.model, base.refiner.base), cached, cached.capacity, capture=True)
    history = warm[0][1]
    checks["adaptive_prefixes"] = []
    for n in PREFIXES:
        prompt = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        prepare_prefix({"original": original, "cache": cached}, drafts, prompt)
        checks["adaptive_prefixes"].append(n)
    checks["adaptive_switch"] = []
    for n in (63, 7):
        # Repeat with a shorter prompt to expose stale cache reads.
        length = n+sum(FORCED)+1
        tokens = history.repeat(1, 1+length//history.size(1))[:, :length].contiguous()
        y = cached(tokens, cached.all_pos[None, :length], cached.make_cache(), True, True, logits_to_keep=1)
        depths = check_switch(adaptive, {15: base, 23: drafts[LONG]}, tokens, y.hidden_states, n)
        checks["adaptive_switch"].append(dict(prefix=n, depths=depths))
    for key, (_, draft) in list(methods.items()):
        methods[key] = cached, draft
    methods["dspine", POLICY] = cached, adaptive
    validate_checks(checks)


def validate_checks(checks):
    if (checks["adaptive_prefixes"] != list(PREFIXES) or checks["adaptive_switch"] !=
            [dict(prefix=n, depths=schedule(FORCED)) for n in (63, 7)]):
        raise ValueError("Missing cache or depth-switch checks")


def evidence(policy, draft, events):
    if policy != POLICY:
        return {}
    advances = [e[2] for e in events]
    depths = list(draft.depths) if events else []
    if depths != schedule(advances):
        raise ValueError("Actual computation differs from verified advance")
    return dict(depths=depths, advances=advances)


def validate_records(records, count):
    for i in range(count):
        expected = records["target/serial"][0, i]["ids"]
        for method in ["target/serial"]+["dspine/"+p for p in (*FIXED, POLICY)]:
            baseline = None
            for rep in (0, 1):
                r = records[method][rep, i]
                if r["ids"] != expected or not re.fullmatch("[0-9a-f]{64}", r.get("trace", "")):
                    raise ValueError("Changed controlled answer or missing trace")
                if method == "dspine/"+POLICY:
                    steps = r["advances"]
                    if (sum(steps) != len(expected)-1 or len(steps) != r["rounds"]
                            or r["depths"] != schedule(steps)):
                        raise ValueError("Unverified depth sequence")
                    # All nonterminal steps include Qwen's next token. The final
                    # step can end on either a match or Qwen's own token.
                    hits = [n-1 for n in steps]
                    delta = r["accepted"]-sum(hits)
                    if delta:
                        if delta != 1 or not hits or hits[-1]+1 > r["depths"][-1]:
                            raise ValueError("Invalid accepted count for adaptive run")
                        hits[-1] += 1
                    if digest([[31, h, n, 0] for h, n in zip(hits, steps)]) != r["trace"]:
                        raise ValueError("Inconsistent verification trace")
                signature = [r["rounds"], r["accepted"], r["trace"]]
                if baseline is not None and signature != baseline:
                    raise ValueError("Repeated verification path changed")
                baseline = signature
