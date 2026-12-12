"""Test verifier consistency and time matched greedy decoding on a physical non-H100 GPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import PANEL_SHA, device_info, digest, panel, read, resolve, snapshot, source, target_model
from .decode import generate
from .pilot import append, load_model, run_one, time_group
from .static import StaticQwen


@torch.inference_mode()
def tiles(net):
    from .matmul import linear
    measures = []
    a, m = net.model.layers[0].self_attn, net.model.layers[0].mlp
    for layer in [a.q_proj, a.k_proj, m.up_proj, m.down_proj, net.lm_head]:
        n, k = layer.weight.shape
        xs = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(xs.float(), layer.weight.float())
        y = linear(xs, layer)
        serial = torch.cat([linear(row[None], layer) for row in xs])
        ratio = float(torch.linalg.vector_norm(y.float()-ref) / torch.linalg.vector_norm(ref))
        same = torch.equal(y, serial)
        if not same or ratio > .005 or not torch.isfinite(y).all():
            raise ValueError(f"Projection check failed: {k=} {n=} {ratio=} {same=}")
        measures.append(dict(k=k, n=n, relative_l2=ratio, same=same))
    print("Matrix checks", measures, flush=True)
    return measures


@torch.inference_mode()
def verify(net, target, prompt, top=8):
    """Restore the exact same prefill before each path. Compare every logit row."""
    gold, _ = generate(net, prompt, None, top+2, set())
    ids = prompt.new_tensor([gold[:top]])
    n = prompt.size(1)
    pos = torch.arange(n+top, device=prompt.device)[None]
    def eval_steps(widths):
        store = target.make_cache()
        target(prompt, pos[:, :n], store, True, False, logits_to_keep=1)
        start = 0
        values = []
        for width in widths:
            end = start+width
            y = target(ids[:, start:end], pos[:, n+start:n+end], store, True, False)
            values.append(y.logits[0].clone())
            start = end
        return torch.cat(values)
    reference = eval_steps([1]*top)
    data = []
    for width in sorted(n for n in target.graphs if 1 < n <= top):
        y = eval_steps([width]+[1]*(top-width))
        matches = int((reference.argmax(-1) == y.argmax(-1)).sum())
        data.append(dict(width=width, identical=torch.equal(y, reference),
                         max_delta=float((y-reference).abs().max()), matches=matches))
    if not torch.isfinite(reference).all():
        raise ValueError("Non-finite static Qwen outputs")
    details = dict(native_same=int((ids.new_tensor(gold[1:top+1]) == reference.argmax(-1)).sum()),
                   rows=top, widths=data)
    print("Row checks", details, flush=True)
    return details


def compare_methods(folder, methods):
    records = defaultdict(dict)
    import json
    for line in (folder / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        records[(r["key"], r["policy"])][r["prompt"], r["repeat"]] = r["ids"]
    ref = records["target", "serial"]
    native = records["target", "hf"]
    out = {}
    for pair in methods:
        rows = records[pair]
        if set(rows) != set(ref) or set(ref) != set(native):
            raise ValueError("Missing paired measurement rows")
        out["/".join(pair)] = dict(pairs=len(rows), native=sum(native[k] == rows[k] for k in ref),
                                   controlled=sum(ref[k] == rows[k] for k in ref))
    return out


def require_ordered_verifier(args):
    """All comparisons of block widths use the tested, row-invariant operations."""
    if getattr(args, "capacity_replay", None) and len(getattr(args, "recipe_runs", None) or []) != 2:
        raise ValueError("Include the two training runs for a depth comparison")
    if getattr(args, "recipe_runs", None) or getattr(args, "recipe_panel", None):
        if (not args.recipe_runs or not args.recipe_panel or not args.final_replay or not args.mtp
                or args.compact or args.equal_weight or args.matched_extra):
            raise ValueError("Supply the paired training runs, reference panel and replay for --mtp")
    if getattr(args, "suffix_ids", None) is not None:
        if args.suffix_ids not in (8192, 32768) or getattr(args, "history", False):
            raise ValueError("Use one registered list size in a separate suffix comparison")
        args.history = True
    if getattr(args, "history", False):
        if getattr(args, "vocabulary", False):
            raise ValueError("Run the request history control separately")
        args.vocabulary = True
    if getattr(args, "tree_temperature", False):
        if getattr(args, "search_sweep", False):
            raise ValueError("Run the temperature and original search studies separately")
        args.search_sweep = True
    if getattr(args, "search_sweep", False):
        if not args.joint or args.depth_sweep or args.node_sweep or args.vocabulary or args.mtp:
            raise ValueError("Use a separate interleaved search comparison")
        args.segments = True
    if getattr(args, "vocabulary", False):
        if args.mtp or args.node_sweep or args.depth_sweep or not args.joint:
            raise ValueError("Use a separate paired vocabulary comparison")
        args.segments = True
    if getattr(args, "depth_sweep", False):
        if args.mtp or args.node_sweep or not args.joint:
            raise ValueError("Compare depth and width in a separate interleaved run")
        args.segments = True
    if getattr(args, "node_sweep", False):
        if args.mtp or not args.joint:
            raise ValueError("The verification width sweep needs its own interleaved run")
        args.segments = True
    if getattr(args, "mtp", False):
        if not args.joint or not (args.compact or getattr(args, "recipe_runs", None)):
            raise ValueError("Compare both seven-slot drafters with interleaved timing")
        args.segments = True
    if getattr(args, "segments", False) and not args.joint:
        raise ValueError("Test shared prefix reads with interleaved methods")
    if args.lengths or args.wide or getattr(args, "segments", False):
        args.ordered = args.check_order = args.uniform_norm = args.uniform_silu = True


def check_widths(diagnostics, widths):
    if not diagnostics:
        raise ValueError("Missing width comparisons")
    for row in diagnostics:
        observed = [a["width"] for a in row["widths"]]
        if (sorted(observed) != sorted(n for n in widths if n != 1)
                or any(not a["identical"] or a["matches"] != row["rows"]
                       for a in row["widths"])):
            raise ValueError("At least one verifier width differs from serial Qwen")


@torch.inference_mode()
def benchmark(args):
    require_ordered_verifier(args)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    source(args.root)
    identity = device_info(args.gpu)
    print("Runtime", identity, flush=True)
    if args.isolate and not args.ordered:
        raise ValueError("Use --ordered to test all attention kernels")
    identity["uniform_norm"] = args.uniform_norm
    identity["uniform_silu"] = args.uniform_silu
    if args.check_order and not args.ordered:
        raise ValueError("Use the chronological verifier for the order check")
    long_tree = args.node_sweep or args.depth_sweep or args.search_sweep
    if args.ordered:
        from .order_check import test_attention
        identity["attention"] = "chronological"
        identity["attention_checks"] = test_attention(shared=args.segments)
        if long_tree:
            identity["attention_32"] = test_attention(shared=True, rows=32)
        print("Attention", identity["attention_checks"], flush=True)
    path = snapshot(args.root)
    warm, cases = panel(path, args.count, args.cap)
    eos = set(read(path / "generation_config.json")["eos_token_id"])
    net = target_model(path, disable_mmap=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    groups = [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("fresh", "supported", "agreement", "repair")),
        ("dflash-deepspec", (("fresh", "open-15-full", "stair-15-full")
                              if args.lengths else ("fresh",))),
        ("eagle3", ("fresh",))]
    if args.wide or args.lengths:
        from .wide import WIDE, LENGTHS
        groups[1] = ("dspark", LENGTHS if args.lengths else WIDE)
        groups.insert(2, ("dflash-author", ("fresh",)))
    if args.lengths:
        groups.append(("peagle", ("fresh", "causal-15")))
    if args.rivals or args.trees:
        from .peers import catalog
        groups[1] = ("dspark", ("fresh", "stair-15-full"))
        groups.insert(2, ("dflash-author", ("fresh",)))
        groups.extend([("peagle", ("fresh", "causal-15")), ("xpress", ("fresh", "full")),
                       ("dspine", ("fresh",))])
        if args.trees:
            groups[-1] = ("dspine", ("fresh", "tree-chain", "tree-unit", "tree-half", "tree-double"))
        identity["peer_sources"] = catalog()["sources"]
    if args.record_drafts:
        from .peers import catalog
        identity["peer_sources"] = catalog()["sources"]
        groups = [groups[0],
                  ("dspark", ("fresh", "stair-15-full", "graph-7", "graph-11", "graph-open", "graph-15")),
                  ("dflash-author", ("fresh", "graph-15")),
                  ("dflash-deepspec", ("fresh", "graph-7", "graph-15")),
                  ("dspine", ("fresh", "graph-15", "graph-tree-chain", "graph-tree-unit",
                              "graph-tree-half", "graph-tree-double"))]
    if args.joint:
        from .joint import joint_groups, mtp_groups, node_groups, register, segment_groups, time_joint
        from .mtp_tree import MTP_TREES
        from .peers import catalog
        if not (args.ordered and args.uniform_norm and args.check_order):
            raise ValueError("The interleaved study requires the checked verifier")
        groups = segment_groups() if args.segments else joint_groups()
        if args.mtp:
            groups = mtp_groups()
        if args.node_sweep:
            groups = node_groups()
        if args.depth_sweep:
            from .joint import depth_groups
            groups = depth_groups()
        if args.search_sweep:
            from .joint import search_groups
            if args.tree_temperature:
                from .temperature import groups as temperature_groups
                groups = temperature_groups()
                identity["tree_temperature"] = [1., 1.5, 2.]
            else:
                groups = search_groups()
                identity["search_study"] = True
        if args.vocabulary:
            import time
            from .joint import history_groups, vocabulary_groups
            from .narrow import training_ids, ORDER_SHA
            groups = history_groups(args.suffix_ids) if args.history else vocabulary_groups()
            start = time.perf_counter()
            vocab = training_ids(args.root)
            identity.update(vocabulary=ORDER_SHA, ranking_seconds=time.perf_counter()-start)
        identity["depth_study"] = args.depth_sweep
        identity["node_study"] = args.node_sweep
        identity["segment_study"] = args.segments
        identity["mtp_study"] = args.mtp
        identity.update(peer_sources=catalog()["sources"], interleaved=True)
    if args.include_local:
        groups.extend([("local-dspark", ("fresh",)), ("local-dflash", ("fresh",))])
    runs = {}
    compact_rules = ("fresh", "graph-7", *MTP_TREES) if args.mtp else ("fresh", "supported", "repair")
    if args.recipe_runs:
        from .recipe_runs import POLICIES, training_set
        step, runs = training_set(args.recipe_runs, args.recipe_panel, args.final_replay,
                                  selection_replay=args.capacity_replay)
        groups.extend((name, POLICIES) for name in runs)
        if step is None:
            from .accumulation import TURNS
            identity.update(fixed_turns=TURNS, updates_by_model={
                key: run[2]["progress"]["step"] for key, run in runs.items()})
        else:
            identity["fixed_update"] = step
        identity.update(validation_replay=sha_file(args.final_replay/"complete.json"),
                        training_sources={key: run[2]["signature"] for key, run in runs.items()})
    elif args.matched_extra or args.final_replay:
        from .matched import fixed_runs
        runs = fixed_runs(args)
        for name in runs:
            policies = compact_rules if name == "compact" and args.mtp else ("fresh",)
            if args.mtp and name != "compact":
                policies = ("fresh", "graph-7", "graph-tree-recursive-15-segments")
            groups.append((name, policies))
        identity.update(fixed_update=2304, validation_replay=sha_file(args.final_replay/"complete.json"))
    elif args.compact:
        groups.append(("compact", compact_rules))
    if args.equal_weight and not runs:
        if not args.compact:
            raise ValueError("The paired control also requires the prefix-trained checkpoint")
        groups.append(("compact-uniform", ("fresh",)))
    identity.update(groups=groups, scope="development", mode="greedy-bf16-static",
                    count=args.count, cap=args.cap, repeats=args.repeats, panel=PANEL_SHA)
    write_json(folder / "identity.json", identity)
    matrix = tiles(net)
    if args.isolate:
        from .isolate import check_ops
        probes = StaticQwen(net, fixed=True, ordered=True)
        output = check_ops(probes, cases[3][1])
        write_json(folder / "operators.json", dict(prompt=4, steps=32, comparisons=output))
        del probes
    if args.trees or args.record_drafts or args.joint:
        from .tree import TreeQwen
        controlled = TreeQwen(net, fixed=True, ordered=args.ordered)
    else:
        controlled = StaticQwen(net, fixed=True, ordered=args.ordered)
    controlled.uniform_norm = args.uniform_norm
    controlled.uniform_silu = args.uniform_silu
    if args.vocabulary:
        controlled.vocabulary_order = vocab
    if args.trees or args.record_drafts or args.joint:
        controlled.capture_tree()
        if args.segments:
            controlled.capture_tree(shared=True)
            if long_tree:
                controlled.capture_tree(k=31, shared=True)
            if args.mtp:
                controlled.capture_tree(k=7, shared=True)
    widths = [*range(1, 9), 12, 16] if args.wide or args.rivals or args.trees or args.record_drafts or args.joint else range(1, 9)
    if args.check_order:
        widths = sorted(set(widths) | {8, 12, 16})
    controlled.capture(range(1, 17) if args.lengths else widths)
    graph = StaticQwen(net, fixed=False)
    graph.capture([1])
    widths = [verify(net, controlled, x, 16 if args.wide or args.lengths or args.rivals or args.trees or args.record_drafts or args.joint else 8) for _, x in warm]
    if args.check_order:
        check_widths(widths, controlled.graphs)
    diagnosis = dict(matrix=matrix, widths=widths)
    if args.check_order and (args.trees or args.record_drafts or args.joint):
        from .order_check import routed_model_check
        diagnosis["branches"] = [routed_model_check(controlled, x) for _, x in warm]
        if args.segments:
            diagnosis["shared"] = [routed_model_check(controlled, x, shared=True) for _, x in warm]
            if long_tree:
                diagnosis["long"] = [routed_model_check(controlled, x, shared=True, rows=32) for _, x in warm]
            if args.node_sweep:
                from .best import audit
                from .best_kernel import from_logp
                from .profile_tree import profile
                sample = torch.randn((12, 15, 16, 16), device="cuda")
                sample[0] = 0
                sample[1] = sample[1].round()
                logp = sample.log_softmax(-1)
                for k in (15, 31):
                    audit(from_logp(logp, k), logp)
                diagnosis["profile"] = profile(controlled, warm[0][1])
            if args.mtp:
                diagnosis["short"] = [routed_model_check(controlled, x, shared=True, rows=8) for _, x in warm]
    if args.lengths:
        from .schedule import profile_steps
        costs = profile_steps(controlled, warm[0][1])
        controlled.latency = costs["seconds"]
        diagnosis.update(capacity=costs)
        print("Verifier seconds by width", controlled.latency, flush=True)
    write_json(folder / "diagnosis.json", diagnosis)
    if args.check_order:
        from .order_check import check_sequences
        exact = check_sequences(folder, net, controlled, cases[:10], eos, args.cap, identity)
        if not exact:
            raise ValueError("Trace mismatch before timing")
    weights = {}
    methods, extras = {}, {}
    with (folder / "results.jsonl").open("x") as timed, (folder / "audits.jsonl").open("x") as checks:
        for key, policies in groups:
            if key == "target":
                for decoder, controls in [(net, ["hf"]), (graph, ["graph"]),
                                          (controlled, ["serial", "block-control"])]:
                    if args.joint:
                        register(methods, decoder, key, controls)
                    else:
                        time_group(args, decoder, key, controls, cases, warm, eos, timed, checks, None)
                continue
            if key in runs and args.recipe_runs:
                from .recipe_runs import load_trained
                model, weights[key] = load_trained(key, runs[key])
            elif key in runs:
                from .matched import load_final
                model, weights[key] = load_final(runs[key])
            elif key in {"compact", "compact-uniform"}:
                from .compact import Compact
                from .train import DATA_SHA
                directory = args.compact if key == "compact" else args.equal_weight
                meta = read(directory / "trained.json")
                ck = directory / "selected.pt"
                if args.equal_weight:
                    expected = "prefix" if key == "compact" else "uniform"
                    if (meta["signature"]["mode"] != expected
                            or meta["progress"]["step"] != 2304):
                        raise ValueError("Expected a complete matched training run")
                if meta["selected_sha256"] != sha_file(ck):
                    raise ValueError("Selected checkpoint changed")
                weights[key] = meta["selected_sha256"]
                state = torch.load(ck, map_location="cpu", weights_only=True)
                if (digest(state["signature"]) != digest(meta["signature"])
                        or state["signature"]["teacher"] != identity["target"]
                        or state["signature"]["data"] != DATA_SHA
                        or digest(state["best"]) != digest(meta["progress"]["best"])):
                    raise ValueError("Compact checkpoint selection differs")
                model = Compact()
                model.load_state_dict(state["model"], strict=True)
                model.eval().requires_grad_(False).bfloat16().cuda()
                del state
            elif key in {"xpress", "dspine"}:
                from .rivals import load_rival
                model, weights[key] = load_rival(args.root, key, net)
            elif key == "peagle":
                from .peagle import load_peagle
                p, weights[key] = resolve(args.root, key)
                model = load_peagle(p)
            elif key == "dflash-author":
                from .wide import author
                p, weights[key] = resolve(args.root, key)
                model = author(args.root, p)
            else:
                p, weights[key] = resolve(args.root, key)
                model = load_model(p, key, disable_mmap=True)
            if args.joint:
                register(methods, controlled, key, policies, model)
                continue
            torch.cuda.reset_peak_memory_stats()
            time_group(args, controlled, key, policies, cases, warm, eos, timed, checks, model)
            print("PEAK", key, torch.cuda.max_memory_allocated(), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        if args.joint:
            extras = time_joint(args, methods, cases, warm, eos, timed, checks)
        for label, prompt in cases:
            r = run_one(controlled, None, "serial", prompt, args.cap, eos)
            append(checks, dict(key="target", policy="end-control", prompt=label, **r))
    match = compare_methods(folder, [(k, p) for k, ps in groups for p in ps])
    print("Parity", match)
    write_json(folder / "receipt.json", dict(
        weights=weights, parity=match, errors={}, status="measured", **extras,
        results_sha256=sha_file(folder / "results.jsonl"), checks_sha256=sha_file(folder / "audits.jsonl")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", required=True, choices=["A6000", "L40S", "L40"])
    ap.add_argument("--compact", type=Path)
    ap.add_argument("--equal-weight", type=Path)
    ap.add_argument("--matched-extra", type=Path)
    ap.add_argument("--final-replay", type=Path)
    ap.add_argument("--recipe-runs", type=Path, nargs="+")
    ap.add_argument("--capacity-replay", type=Path)
    ap.add_argument("--recipe-panel", type=Path)
    study = ap.add_mutually_exclusive_group()
    study.add_argument("--wide", action="store_true")
    study.add_argument("--lengths", action="store_true")
    study.add_argument("--rivals", action="store_true")
    study.add_argument("--trees", action="store_true")
    study.add_argument("--record-drafts", action="store_true")
    study.add_argument("--joint", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--node-sweep", action="store_true")
    ap.add_argument("--depth-sweep", action="store_true")
    ap.add_argument("--search-sweep", action="store_true")
    ap.add_argument("--tree-temperature", action="store_true")
    ap.add_argument("--vocabulary", action="store_true")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--suffix-ids", type=int, choices=(8192, 32768))
    ap.add_argument("--segments", action="store_true")
    ap.add_argument("--ordered", action="store_true")
    ap.add_argument("--check-order", action="store_true")
    ap.add_argument("--isolate", action="store_true")
    ap.add_argument("--uniform-norm", action="store_true")
    ap.add_argument("--uniform-silu", action="store_true")
    ap.add_argument("--include-local", action="store_true")
    ap.add_argument("--count", type=int, default=10, choices=[10, 20, 30])
    ap.add_argument("--cap", type=int, default=128, choices=[128, 256])
    ap.add_argument("--repeats", type=int, default=2, choices=[2, 4])
    torch.manual_seed(42)
    benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
