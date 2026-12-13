"""Measure Qwen verification separately and check every optimized output on real inputs."""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import statistics

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import device_info, digest, panel, read, snapshot, source, target_model
from .graphdraft import prepare
from .grouped_qwen import FusedQwen, GroupedQwen
from .native_panel import LIMIT
from .pilot import run_one
from .rivals import load_rival
from .tree import TreeQwen

TREE = "graph-tree-best31-t20-flex-shared"
SCHEMES = {"original": TreeQwen, "grouped": GroupedQwen, "fused": FusedQwen}
GRAPHS = (1, 8, 12, 16)
POLICIES = ("serial", "graph-15", TREE)


def order(names):
    """Every method occupies each ordinal position twice."""
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Require three different verification paths")
    return list(itertools.permutations(names))


def select(cases):
    indexed = sorted(cases, key=lambda pair: (pair[1].size(1), pair[0]))
    if len(indexed) != 30 or len({k for k, _ in indexed}) != 30:
        raise ValueError("Expected the original 30 questions")
    return [indexed[j] for j in (0, 5, 11, 17, 23, 29)]


def require_equal(x, y, label):
    if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
        raise ValueError(f"Changed {label}")


def check_linear(net):
    from .matmul import linear
    from .projection_group import projected

    checks = []
    for index in (0, len(net.model.layers)-1):
        layer = net.model.layers[index]
        a, m = layer.self_attn, layer.mlp
        for width in (*GRAPHS, 32):
            x = torch.randn((1, width, 4096), device="cuda", dtype=torch.bfloat16)
            for group in ((a.q_proj, a.k_proj, a.v_proj), (m.gate_proj, m.up_proj)):
                out = projected(x, *group)
                for value, mat in zip(out, group, strict=True):
                    require_equal(value, linear(x, mat), f"projection layer {index} width {width}")
                    if not value.is_contiguous() or not torch.isfinite(value).all():
                        raise ValueError("Nonfinite or noncontiguous projection")
                checks.append([index, width, len(out)])
    return checks


def create(net, cls):
    decoder = cls(net, capacity=LIMIT, fixed=True, ordered=True)
    decoder.uniform_norm = decoder.uniform_silu = True
    decoder.capture(GRAPHS)
    for nodes in (15, 31):
        decoder.capture_tree(k=nodes, shared=True)
    return decoder


def warm_sequences(decoders, drafts, prompts, eos, *, policies=POLICIES):
    result = {}
    for name, prompt in prompts:
        baseline = None
        records = []
        for policy in policies:
            reference = None
            for scheme, model in decoders.items():
                rec = run_one(model, drafts.get(policy), policy, prompt, 128, eos, audit=True)
                if baseline is None:
                    baseline = rec["ids"]
                if rec["ids"] != baseline:
                    raise ValueError(f"Different tokens for {name} {policy} {scheme}")
                evidence = dict(output=digest(rec["ids"]), length=len(rec["ids"]),
                                rounds=rec["rounds"], accepted=rec["accepted"], trace=digest(rec["events"]))
                if reference is None:
                    reference = evidence
                if evidence != reference:
                    raise ValueError(f"Different accepted path for {name} {policy} {scheme}")
                records.append(dict(scheme=scheme, policy=policy, **evidence))
        result[name] = records
    return result


def prepare_prefix(decoders, drafts, prompt):
    n = prompt.size(1)
    pos = decoders["original"].all_pos[None]
    caches = {}
    for scheme, model in decoders.items():
        cache = caches[scheme] = model.make_cache()
        y = model(prompt, pos[:, :n], cache, True, True, logits_to_keep=1)
        if scheme == "original":
            base = y
        else:
            require_equal(y.logits, base.logits, "prompt logits")
    tokens = torch.cat([prompt, base.logits[:, -1].argmax(-1, keepdim=True)], 1)
    anchor = tokens[:, n:n+1]
    probes = {"serial": (anchor, None)}
    for policy, draft in drafts.items():
        draft.begin(tokens, base, pos, n)
        block, _ = draft.propose(tokens, n)
        tree = draft.refiner.tree if hasattr(draft, "generate_tree") else None
        ids = torch.cat([anchor, block.ids], 1)
        probes[policy] = ids, tree
        if policy == "graph-15":
            for width in (8, 12):
                probes[f"prefix-{width}"] = ids[:, :width], None

    def step(scheme, policy):
        model, cache = decoders[scheme], caches[scheme]
        ids, tree = probes[policy]
        cache.size = n
        if tree is not None:
            return model.verify_tree(ids, tree, cache, shared=True)
        return model(ids, pos[:, n:n+ids.size(1)], cache, True, True)

    for policy, (ids, _) in probes.items():
        expected = step("original", policy)
        relevant = slice(n, n+ids.size(1))
        if not torch.isfinite(expected.logits).all():
            raise ValueError("Invalid Qwen logits")
        for scheme in decoders:
            if scheme == "original":
                continue
            actual = step(scheme, policy)
            require_equal(actual.logits, expected.logits, "logits")
            for j, (x, y) in enumerate(zip(actual.hidden_states, expected.hidden_states, strict=True)):
                require_equal(x, y, f"layer {j} hidden state")
            require_equal(decoders[scheme].storage[..., relevant, :],
                          decoders["original"].storage[..., relevant, :], "written KV")
    return step


def time_step(step, scheme, policy, repeats=5):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    begin.record()
    for _ in range(repeats):
        step(scheme, policy)
    end.record()
    end.synchronize()
    elapsed_ms = begin.elapsed_time(end)/repeats
    if not 0 < elapsed_ms < math.inf:
        raise ValueError("Invalid event time")
    return elapsed_ms


@torch.inference_mode()
def measure(args):
    args.out.mkdir(parents=True, exist_ok=False)
    identity = device_info(args.gpu)
    source(args.root)
    path = snapshot(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    warm, cases = panel(path, 30, 128, device="cuda")
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    net = target_model(path, disable_mmap=True)
    checks = dict(linear=check_linear(net))
    print("PROJECTION CHECKS", len(checks["linear"]), flush=True)
    decoders = {key: create(net, cls) for key, cls in SCHEMES.items()}
    weights, identity["dspine"] = load_rival(args.root, "dspine", net)
    drafts = prepare(weights, "dspine", POLICIES[1:], decoders["original"])
    checks["answers"] = warm_sequences(decoders, drafts, warm, eos)
    print("SEQUENCE CHECKS", list(checks["answers"]), flush=True)
    write_json(args.out/"checks.json", checks)
    observations = []
    for name, prompt in select(cases):
        step = prepare_prefix(decoders, drafts, prompt)
        for policy in POLICIES:
            for scheme in decoders:
                step(scheme, policy)
            timings = []
            for seq in order(decoders):
                timings.append({s: time_step(step, s, policy) for s in seq})
            medians = {s: statistics.median(row[s] for row in timings) for s in decoders}
            record = dict(prompt=name, length=prompt.size(1), policy=policy, medians_ms=medians,
                          timing_ms=timings, order=[list(x) for x in order(decoders)])
            observations.append(record)
            print("VERIFY", name, record["length"], policy, medians, flush=True)
    write_json(args.out/"complete.json",
               dict(identity=identity, checks=sha_file(args.out/"checks.json"), results=observations,
                    peak_bytes=torch.cuda.max_memory_allocated(), replays_per_event=5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu", required=True, choices=("A6000", "L40", "L40S"))
    measure(parser.parse_args())
