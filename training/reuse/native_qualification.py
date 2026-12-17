"""Exercise the native DSpark evaluator and the added controls with real CPU weights."""
from __future__ import annotations

from pathlib import Path

import torch

from .artifacts import digest, read, source, target_model
from .check_narrow import CPUVerifier
from .decode import generate
from .graphdraft import prepare
from .joint import check_adapters
from .native_panel import author_dspark, deepspec_usage, groups, requests, truncation_checks, validate_ids
from .pilot import load_model, replay
from .rivals import load_rival
from .temperature import check_scores
from .tree import audit_tree


@torch.inference_mode()
def qualify(args):
    root = args.root
    source(root)
    torch.manual_seed(42)
    profile = args.profile or "joint"
    if profile not in ("compact", "joint", "fold"):
        raise ValueError("CPU qualification supports joint, compact and fold")
    for count in (30, 32):
        data = requests(root, args.study, count, profile)
        print("INPUTS", count, data["workload"], max(map(len, data["inputs"])), digest(data), flush=True)
    net = target_model(Path(data["paths"]["target"]), device="cpu", disable_mmap=True)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    decoder = CPUVerifier(net, capacity=96, fixed=False)
    eos, cap = data["eos"], 14
    serial, _ = generate(decoder, prompt, None, cap, set(eos))
    ordinary = net.generate(prompt, do_sample=False, max_new_tokens=cap, eos_token_id=eos,
                            attention_mask=torch.ones_like(prompt), pad_token_id=eos[0])
    baseline = ordinary[0, prompt.size(1):].tolist()
    validate_ids(baseline, cap, eos)
    if profile in ("compact", "fold"):
        from . import history_benchmark as history
        warm = [("a", prompt.repeat(1, 3)), ("b", prompt)]
        if profile == "fold":
            from .fold_benchmark import prepare as fold_methods
            methods, stats = fold_methods(history.load(root), decoder, net, warm, capture=False)
            print("FOLDED PROJECTION", stats, flush=True)
        else:
            methods = history.methods_for(history.load(root), decoder, net, capture=False)
            checks = check_adapters(methods, warm) + history.checks(methods, warm)
            print("HISTORY CHECKS", len(checks), flush=True)
        for (key, p), (target, draft) in methods.items():
            if hasattr(draft, "generate_tree"):
                ids, events = draft.generate_tree(target, prompt, cap, set(eos), audit=True)
                audit_tree(events, ids, set(eos), cap)
            else:
                ids, events = generate(target, prompt, draft, cap, set(eos), audit=True)
                replay(events, ids, set(eos), cap)
            print("POLICY", key, p, len(events), ids == serial, ids == baseline, flush=True)
            if ids != (baseline if p == "native" else serial):
                raise ValueError("Compact differs from the corresponding Qwen verifier")
        return
    for key, policies in groups("joint"):
        if key not in ("dspark", "dspine"):
            continue
        if key == "dspark":
            weights = load_model(Path(data["paths"][key]), key, "cpu", disable_mmap=True)
            author = author_dspark(net, weights)
            author.args.max_new_tokens = cap
            sample = author.generate_one_sample(input_ids=prompt, stop_token_ids=eos)
            output = sample.output_ids[0, prompt.size(1):].tolist()
            validate_ids(output, cap, eos)
            if sample.verify_count == 0 or output != baseline:
                raise ValueError("Native DSpark disagrees on the startup request")
            info = deepspec_usage(sample, len(output), cap)
            print("DEEPSPEC", info, len(output), "tokens", flush=True)
            del author
        else:
            weights, _ = load_rival(root, key, decoder, "cpu")
        graphs = prepare(weights, key, policies, decoder, capture=False)
        methods = {(key, p): (decoder, g) for p, g in graphs.items()}
        warm = [("a", prompt.repeat(1, 3)), ("b", prompt)]
        checks = check_adapters(methods, warm) + truncation_checks(methods, warm)
        checks.extend(check_scores(methods, warm, paired_subset=True))
        print("CHECKS", key, len(checks), flush=True)
        for p, draft in graphs.items():
            if hasattr(draft, "generate_tree"):
                ids, events = draft.generate_tree(decoder, prompt, cap, set(eos), audit=True)
                audit_tree(events, ids, set(eos), cap)
            else:
                ids, events = generate(decoder, prompt, draft, cap, set(eos), audit=True)
                replay(events, ids, set(eos), cap)
            print("POLICY", key, p, len(events), ids == serial, ids == baseline, flush=True)
            if ids != serial:
                raise ValueError("Controlled method differs from the verifier")
        del draft, graphs, methods, weights
