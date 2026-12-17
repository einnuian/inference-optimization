"""Benchmark complete batch-one Experiment 2 and ordinary Qwen responses on the same GPU."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import mean, median

import torch

from . import reserve_b, reserve_rollout, reserve_teacher, reserve_response, reserve_logit_drift
from . import sampling_correction
from .candidate_retention import sha_file, write_json
from .qualify_released import mismatch
from .released_development import PANEL, device_uuid, read_panel
from .reserve_b import ReserveB, ReserveConfig
from .reserve_response import configure_target_heads, qwen_response, reserve_response as generate_reserve


def load_panel(path, tokenizer, cap, context):
    if path.resolve() == PANEL.resolve():
        rows = read_panel()
    elif path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text())["rows"]
    prompts = []
    seen = set()
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or repeated panel ID: {key!r}")
        seen.add(key)
        tokens = list(tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False,
                                                    add_generation_prompt=True, enable_thinking=False))
        if not tokens or len(tokens) + cap > context:
            raise ValueError(f"Prompt {key} plus the output cap exceeds the agreed context or is empty")
        prompts.append((key, row.get("source", row.get("benchmark")), tokens))
    if not prompts:
        raise ValueError("The panel is empty")
    return prompts


def _adapter_without_direct_prefill(source):
    tree = ast.parse(source)
    removed = 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "QwenBranchTeacher":
            kept = []
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name == "begin_full_prompt":
                    removed += 1
                else:
                    kept.append(member)
            node.body = kept
    return ast.dump(tree, include_attributes=False), removed


def _rollout_without_training_cycle(source):
    tree = ast.parse(source)
    removed = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train_cycle"]
    tree.body = [node for node in tree.body if node not in removed]
    return ast.dump(tree, include_attributes=False), len(removed)


def source_compatibility(expected, sources, training_source_release=None):
    """Authenticate old files and permit only reviewed inference-compatible source differences."""
    hashes = {name: sha_file(path) for name, path in sources.items()}
    changed = {name for name, digest in hashes.items() if expected.get(name) != digest}
    evidence = {"mode": "exact", "checkpoint_source_sha256": {name: expected.get(name) for name in sources},
                "inference_source_sha256": hashes, "permitted_differences": {}}
    if training_source_release is None:
        if changed:
            raise ValueError("The trained drafter, verifier or target adapter source differs; "
                             "supply an authenticated --training-source-release for reviewed inference changes")
        return hashes, evidence
    old = {name: Path(training_source_release) / "training" / name for name in sources}
    if any(sha_file(path) != expected.get(name) for name, path in old.items()):
        raise ValueError("The supplied training source release differs from the checkpoint source hashes")
    evidence.update(mode="authenticated_training_release", training_source_release=str(Path(training_source_release).resolve()))
    for name in changed:
        prior, current = old[name].read_text(), sources[name].read_text()
        if name == "reserve_teacher.py":
            old_ast, old_added = _adapter_without_direct_prefill(prior)
            new_ast, new_added = _adapter_without_direct_prefill(current)
            if old_added != 0 or new_added != 1 or old_ast != new_ast:
                raise ValueError("The inference adapter changes more than the added full-prompt prefill method")
            evidence["permitted_differences"][name] = "Only begin_full_prompt is added; all historical adapter AST nodes match"
        elif name == "reserve_rollout.py":
            old_ast, old_count = _rollout_without_training_cycle(prior)
            new_ast, new_count = _rollout_without_training_cycle(current)
            if old_count != 1 or new_count != 1 or old_ast != new_ast:
                raise ValueError("The rollout changes inference verifier, helpers or imports")
            evidence["permitted_differences"][name] = "Only train_cycle differs; verifier, helpers and imports match as AST"
        else:
            raise ValueError(f"The trained architecture source differs: {name}")
    return hashes, evidence


def load_drafter(path, revision, runtime, device, *, training_source_release=None):
    inputs = (reserve_b, reserve_rollout, reserve_teacher)
    sources = {Path(m.__file__).name: Path(m.__file__) for m in inputs}
    record = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    signature = record["signature"]
    step = record.get("step", record.get("completed_steps"))
    if not isinstance(step, int) or step < 1 or "model" not in record:
        raise ValueError("Supply a trained ReserveB state dictionary with a positive update count")
    if signature["teacher_revision"] != revision or signature["runtime"] != runtime:
        raise ValueError("The target revision or inference environment differs from the training record")
    hashes, compatibility = source_compatibility(signature["source_sha256"], sources, training_source_release)
    cfg = signature["config"]
    if record.get("config", cfg) != cfg:
        raise ValueError("The candidate architecture differs from its training signature")
    config = ReserveConfig(**cfg)
    with torch.device("meta"):
        model = ReserveB(config)
    model.load_state_dict(record["model"], assign=True)
    model = model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    return model, {"update": step, "config": cfg, "training_temperature": signature["temperature"],
                   "training_purpose": signature.get("purpose"), "supervised_rows": record.get("supervised_rows"),
                   "source_sha256": hashes, "inference_source_compatibility": compatibility}


def seed_for(seed, repeat, key, mode):
    material = json.dumps([seed, repeat, key, mode], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") % (2**63 - 1)


def summary_totals(records, gpu_count):
    groups = defaultdict(Counter)
    ttfts = defaultdict(list)
    for record in records:
        key = record["mode"], record["arm"]
        group = groups[key]
        if "ttft_seconds" in record:
            ttfts[key].append(record["ttft_seconds"])
        group["requests"] += 1
        for key in ("committed_tokens", "prefill_seconds", "decode_seconds", "request_seconds"):
            group[key] += record[key]
        group["initial_target_tokens"] += record.get("initial_target_tokens", 0)
    result = {}
    for (mode, arm), counts in groups.items():
        tokens, seconds = counts["committed_tokens"], counts["request_seconds"]
        first_tokens = sorted(ttfts[mode, arm])
        result.setdefault(mode, {})[arm] = {
            **counts, "tokens_per_request_second": tokens / seconds,
            "tokens_per_decode_second": tokens / counts["decode_seconds"], "gpu_seconds": seconds * gpu_count,
            "gpu_seconds_per_1000_tokens": 1000 * gpu_count * seconds / tokens,
            "ttft_requests": len(first_tokens),
            "ttft_mean_seconds": mean(first_tokens) if first_tokens else None,
            "ttft_median_seconds": median(first_tokens) if first_tokens else None,
            "ttft_p95_seconds": first_tokens[math.ceil(.95 * len(first_tokens)) - 1] if first_tokens else None}
    return result


@contextmanager
def target_projection_math(reference_head, verifier_head):
    """Select full FP32 matrix multiplication for both arms of an opt-in benchmark process."""
    requested = "fp32" in (reference_head, verifier_head)
    previous = torch.get_float32_matmul_precision()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    override = os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    try:
        if requested:
            torch.set_float32_matmul_precision("highest")
            if override == "1" or torch.backends.cuda.matmul.allow_tf32:
                raise RuntimeError("The FP32 head requires CUDA matmul with TF32 disabled; check the process override")
        yield {"scope": "both arms in this benchmark process", "previous_precision": previous,
               "effective_precision": torch.get_float32_matmul_precision(), "previous_allow_tf32": previous_tf32,
               "effective_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cublas_tf32_override": override}
    finally:
        if requested:
            torch.set_float32_matmul_precision(previous)


def run(args):
    reference_head = getattr(args, "reference_head", "native")
    verifier_head = getattr(args, "verifier_head", "native")
    with target_projection_math(reference_head, verifier_head) as math_settings:
        return _run(args, reference_head, verifier_head, math_settings)


def _run(args, reference_head, verifier_head, math_settings):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable CUDA GPU to this batch-one benchmark")
    allocated = os.environ.get("SLURM_GPUS_ON_NODE")
    if allocated and allocated != "1":
        raise ValueError(f"Run both arms on one allocated GPU (SLURM_GPUS_ON_NODE={allocated})")
    device = torch.device("cuda", 0)
    snapshot = json.loads(args.teacher_snapshot.read_text())
    revision, snapshot_path = snapshot["revision"], Path(snapshot["path"])
    if (snapshot["model_id"] != "Qwen/Qwen3-8B" or not re.fullmatch("[0-9a-f]{40}", revision)
            or snapshot_path.name != revision):
        raise ValueError("Supply the project's pinned Qwen3-8B teacher snapshot")
    runtime = {package: version(package) for package in ("torch", "transformers")}
    first_token_mode = getattr(args, "first_token_mode", "speculative")
    if first_token_mode not in {"speculative", "direct"}:
        raise ValueError("First-token mode must be speculative or direct")
    model, checkpoint = load_drafter(args.checkpoint, revision, runtime, device,
                    training_source_release=getattr(args, "training_source_release", None))
    temperature = args.temperature if args.temperature is not None else checkpoint["training_temperature"]
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Pass a finite positive sampling temperature")
    native_target = AutoModelForCausalLM.from_pretrained(str(snapshot_path), local_files_only=True,
                trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    native_target.eval().requires_grad_(False)
    target, teacher = configure_target_heads(native_target, model.c, reference_head=reference_head,
                                             verifier_head=verifier_head)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_path), local_files_only=True, trust_remote_code=False)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = target.config.eos_token_id
    eos = frozenset([eos] if isinstance(eos, int) else (eos or []))
    context = min(8192, target.config.max_position_embeddings)
    prompts = load_panel(args.panel, tokenizer, args.max_new_tokens, context)
    warmup = prompts[-min(args.warmup_prompts, len(prompts)):] if args.warmup_prompts else []
    args.out.mkdir(parents=True, exist_ok=False)
    identity = {
        "target_revision": revision, "target_snapshot_sha256": sha_file(args.teacher_snapshot),
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha_file(args.checkpoint), **checkpoint,
        "runtime": runtime, "gpu_model": torch.cuda.get_device_name(device), "gpu_uuid": device_uuid(),
        "gpu_count": 1, "cuda_runtime": torch.version.cuda, "node": socket.gethostname(),
        "job_id": os.environ.get("SLURM_JOB_ID"), "panel": str(args.panel.resolve()),
        "panel_sha256": sha_file(args.panel), "panel_size": len(prompts), "warmup_ids": [p[0] for p in warmup],
        "template": "Qwen tokenizer, add_generation_prompt=True, enable_thinking=False", "batch_size": 1,
        "target_dtype": "bfloat16", "draft_dtype": "bfloat16", "attention": "sdpa",
        "target_output_heads": {
            "ordinary_serial": reference_head, "reserve_verifier": verifier_head,
            "reserve_direct_first": reference_head if first_token_mode == "direct" else None,
            "comparison_reference": "ordinary serial Qwen with the selected reference output head",
            "matmul": math_settings,
            "native": "stored BF16 weights and native Qwen projection",
            "fp32": "stored weights converted once to FP32 before timing; FP32 projection in vocabulary chunks of 4096 with TF32 disabled",
        },
        "decode": args.decode, "temperature": temperature, "sampling": "unfiltered target softmax",
        "stochastic_laws": {"qwen": "serial cached Qwen logits", "reserve": "parallel verifier logits"},
        "numerical_comparison": "BF16 kernel shapes can change target conditionals on the same prefix",
        "inference_verifier": "training.sampling_correction.verify_logits",
        "proposal_temperature": 1.0, "seed": args.seed, "repeats": args.repeats,
        "first_token_policy": {"qwen": "direct", "reserve": first_token_mode},
        "initial_target_token_accounting": "Initial target tokens are included in response totals and counted separately from speculative rounds",
        "stochastic_rng_policy": "Both arms start with the same per-request seed. Direct first-token mode samples Qwen first. "
                                 "Later proposal and verification draws advance the speculative stream separately.",
        "eos": sorted(eos), "max_new_tokens": args.max_new_tokens, "context_limit": context,
        "ttft_definition": "Synchronized elapsed time from generation start to the first host-visible output token; "
                           "includes prompt processing and target selection, plus initial draft verification in speculative mode; "
                           "excludes loading, tokenization and transport",
        "ttft_percentile": "Nearest rank: sorted sample at ceil(0.95 * request count), one-based",
        "ttft_timing": "One first-output synchronization per request, shared with phase timing during profiling",
        "conditional_drift_first_token_policy": "speculative",
        "phase_profile": args.profile_rounds, "benchmark_source_sha256": {
            Path(p).name: sha_file(Path(p)) for p in (
                __file__, reserve_response.__file__, reserve_logit_drift.__file__, sampling_correction.__file__)}}
    write_json(args.out / "run.json", identity)
    metrics = []
    round_counts = defaultdict(lambda: defaultdict(Counter))
    profile_ids = {}
    mismatches = []
    probe_prefixes = []

    def generate(arm, prompt, mode, seed, profile=False):
        options = dict(cap=args.max_new_tokens, mode=mode, temperature=temperature, eos=eos,
                       generator=torch.Generator(device=device).manual_seed(seed))
        if arm == "qwen":
            return qwen_response(target, prompt, **options)
        return generate_reserve(model, teacher, prompt, profile=profile, first_token_mode=first_token_mode, **options)

    with (args.out / "responses.jsonl").open("x") as dst:
        for repeat in range(args.repeats):
            for mode in args.decode:
                for arm in ("qwen", "reserve"):
                    for key, _, prompt in warmup:
                        generate(arm, prompt, mode, seed_for(args.seed, -1, key, mode))
                for index, (key, source, prompt) in enumerate(prompts):
                    seed = seed_for(args.seed, repeat, key, mode)
                    pair = {}
                    order = ("qwen", "reserve") if (repeat + index) % 2 == 0 else ("reserve", "qwen")
                    for arm in order:
                        result = generate(arm, prompt, mode, seed)
                        result.update(arm=arm, mode=mode, repeat=repeat, id=key, source=source,
                                      seed=seed, prompt_ids=prompt, gpu_seconds=result["request_seconds"],
                                      tokens_per_request_second=result["committed_tokens"] / result["request_seconds"],
                                      tokens_per_decode_second=result["committed_tokens"] / result["decode_seconds"])
                        print(json.dumps(result), file=dst, flush=True)
                        pair[arm] = result["completion_ids"]
                        if arm == "reserve":
                            if repeat == 0 and args.profile_rounds:
                                profile_ids[mode, key] = result["completion_ids"]
                            for row in result["rounds"]:
                                counts = round_counts[mode][row["round"]]
                                counts["verifications"] += 1
                                for metric in ("proposed", "reached", "accepted", "bonuses", "corrections", "committed"):
                                    counts[metric] += row[metric]
                        metrics.append({k: result[k] for k in ("mode", "arm", "committed_tokens", "prefill_seconds",
                                                               "decode_seconds", "request_seconds", "ttft_seconds",
                                                               "initial_target_tokens")})
                    if repeat == 0 and index < 2:
                        # Sample both the prompt endpoint and a committed serial-Qwen prefix.
                        completion = pair["qwen"]
                        for offset in sorted({0, min(8, len(completion) - 1)}):
                            probe_prefixes.append((key, mode, offset, prompt + completion[:offset]))
                    if mode == "greedy":
                        divergence = mismatch(pair["qwen"], pair["reserve"])
                        if divergence is not None:
                            mismatches.append({"id": key, "repeat": repeat, "zero_based_token": divergence})

    if args.profile_rounds:
        # Replay once after all timed requests. Synchronized diagnostic times never enter speed ratios.
        with (args.out / "round-profile.jsonl").open("x") as dst:
            for mode in args.decode:
                for key, _, prompt in prompts:
                    seed = seed_for(args.seed, 0, key, mode)
                    result = generate("reserve", prompt, mode, seed, profile=True)
                    if result["completion_ids"] != profile_ids[mode, key]:
                        raise RuntimeError(f"The phase profile changed the timed completion for {key} ({mode})")
                    print(json.dumps({"id": key, "mode": mode, "seed": seed, "completion_ids": result["completion_ids"],
                                      "first_token_mode": result["first_token_mode"],
                                      "initial_target_tokens": result["initial_target_tokens"],
                                      "rounds": result["rounds"]}), file=dst, flush=True)
    probes = []
    for key, mode, offset, prefix in probe_prefixes:
        seed = seed_for(args.seed, -2 - offset, key, mode)
        generator = torch.Generator(device=device).manual_seed(seed)
        drift = reserve_logit_drift.measure_drift(model, teacher, prefix, cap=min(32, args.max_new_tokens-offset),
                    mode=mode, temperature=temperature, eos=eos, generator=generator, max_rounds=2)
        probes.append({"id": key, "mode": mode, "serial_completion_prefix_tokens": offset,
                       "seed": seed, **drift})
    drift_path = args.out / "conditional-drift.json"
    write_json(drift_path, {"target_revision": revision, "checkpoint_sha256": identity["checkpoint_sha256"],
               "temperature": temperature, "first_token_policy": "speculative",
               "target_output_heads": {"ordinary_serial": reference_head, "reserve_verifier": verifier_head},
               "scope": "Legacy speculative-first diagnostic; direct-first response parity uses the paired response check",
               "probes": probes})
    totals = summary_totals(metrics, identity["gpu_count"])
    speedup = {mode: pair["reserve"]["tokens_per_request_second"] / pair["qwen"]["tokens_per_request_second"]
               for mode, pair in totals.items() if not mismatches}
    write_json(args.out / "summary.json", {"totals": totals, "target_output_heads": identity["target_output_heads"],
               "request_throughput_ratio_reserve_over_qwen": speedup,
               "greedy_pairs": args.repeats * len(prompts) if "greedy" in args.decode else 0,
               "greedy_mismatches": mismatches, "round_totals_by_mode": round_counts,
               "conditional_drift_sha256": sha_file(drift_path), "responses_sha256": sha_file(args.out / "responses.jsonl")})
    if mismatches:
        raise RuntimeError(f"{len(mismatches)} greedy pairs diverged; inspect responses.jsonl and summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-snapshot", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--training-source-release", type=Path,
                        help="Authenticate checkpoint-era source and allow the reviewed inference-compatible adapter and training-only changes")
    parser.add_argument("--first-token-mode", choices=("speculative", "direct"), default="speculative",
                        help="Direct releases Qwen's full-prompt first token before drafting; speculative preserves the historical path")
    parser.add_argument("--reference-head", choices=("native", "fp32"), default="native",
                        help="Output projection for ordinary serial Qwen and direct-first selection")
    parser.add_argument("--verifier-head", choices=("native", "fp32"), default="native",
                        help="Output projection for all target verification rows, including the bonus")
    parser.add_argument("--panel", type=Path, default=PANEL, help="JSON with a rows array or JSONL with id and messages")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--decode", nargs="+", choices=("greedy", "stochastic"), default=["greedy", "stochastic"])
    parser.add_argument("--temperature", type=float, help="Default uses the checkpoint's stochastic target temperature")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup-prompts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile-rounds", action="store_true", help="Replay the first repetition for phase timing")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_new_tokens < 1 or args.warmup_prompts < 0:
        parser.error("Repeats and the output cap must be positive; warmup count must be nonnegative")
    if len(set(args.decode)) != len(args.decode):
        parser.error("Specify each decode law once")
    run(args)


if __name__ == "__main__":
    main()
