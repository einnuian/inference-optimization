"""Measure the four selected native drafters and their paired Qwen reference on the fixed panel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from .candidate_retention import sha_file, write_json
from .native_export_contract import METHODS, RECEIPT, TARGET, verify_export
from .qualify_released import mismatch, peagle_build
from .released_accounting import account
from .released_development import CAP, PANEL, PANEL_SHA, Eager, Serving, device_uuid, read_panel

REPEATS = 2
WARMUP = 2
COUNT_KEYS = ("verification_rounds", "proposed_tokens", "accepted_tokens", "accepted_before_cap")


def seed_for(repeat, key, law):
    material = json.dumps([42, repeat, key, law], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") % (2**63 - 1)


def peagle_request_params(law, temperature, seed, eos):
    return dict(temperature=temperature if law == "stochastic" else 0.0, top_k=-1, top_p=1.,
                min_p=0., repetition_penalty=1., frequency_penalty=0., presence_penalty=0.,
                max_tokens=CAP, stop_token_ids=eos, seed=seed, detokenize=False)


def verify_peagle_runtime(engine, draft):
    cfg = engine.llm.llm_engine.vllm_config.speculative_config
    if draft:
        if (cfg is None or cfg.method != "eagle3" or not cfg.parallel_drafting or cfg.num_speculative_tokens != 7
                or cfg.draft_sample_method != "greedy" or cfg.rejection_sample_method != "standard"):
            raise ValueError("P-EAGLE requires seven deterministic proposals with standard target rejection sampling")
    elif cfg is not None:
        raise ValueError("The reference vLLM engine has a speculative decoder")


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def emit(stream, row):
    print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)


def validate_output(tokens, eos):
    if (not tokens or len(tokens) > CAP or any(t in eos for t in tokens[:-1])
            or (len(tokens) < CAP and tokens[-1] not in eos)):
        raise ValueError("The response violates the registered cap or EOS policy")


def timed_call(generate):
    import torch
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = generate()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def response_row(arm, repeat, prompt, law, seconds, tokens, counts, eos):
    key, source, prefix = prompt
    validate_output(tokens, eos)
    return dict(arm=arm, id=key, source=source, repeat=repeat, mode=law, seed=seed_for(repeat, key, law),
                prompt_ids=prefix, completion_ids=tokens, stop_reason="eos" if tokens[-1] in eos else "cap",
                committed_tokens=len(tokens), request_seconds=seconds, gpu_seconds=seconds,
                tokens_per_request_second=len(tokens) / seconds, gpu_seconds_per_1000_tokens=1000 * seconds / len(tokens),
                **counts)


def summarize(records, law, prompt_ids, repeats=REPEATS):
    pairs = defaultdict(dict)
    totals = defaultdict(Counter)
    for r in records:
        key = (r["repeat"], r["id"])
        arm = r["arm"]
        if (r["mode"] != law or arm not in ("qwen", "draft") or arm in pairs[key]
                or len(r["completion_ids"]) != r["committed_tokens"] or r["committed_tokens"] <= 0
                or not math.isfinite(r["request_seconds"]) or r["request_seconds"] <= 0):
            raise ValueError("Invalid, repeated or mismatched native response")
        pairs[key][arm] = r
        t = totals[arm]
        t["requests"] += 1
        t["committed_tokens"] += r["committed_tokens"]
        t["request_seconds"] += r["request_seconds"]
        if arm == "draft":
            if (not all(type(r[k]) == int and r[k] >= 0 for k in COUNT_KEYS)
                    or not r["accepted_tokens"] <= r["accepted_before_cap"] <= r["proposed_tokens"] <= 7 * r["verification_rounds"]
                    or r["accepted_tokens"] > r["committed_tokens"]):
                raise ValueError("Invalid drafter count units")
            t.update({k: r[k] for k in COUNT_KEYS})
    keys = {(repeat, key) for repeat in range(repeats) for key in prompt_ids}
    if set(pairs) != keys or any(set(p) != {"qwen", "draft"} for p in pairs.values()):
        raise ValueError("Incomplete paired prompt coverage")
    divergences = []
    for (repeat, key), pair in sorted(pairs.items()):
        ar, draft = pair["qwen"], pair["draft"]
        if ar["prompt_ids"] != draft["prompt_ids"] or ar["seed"] != draft["seed"]:
            raise ValueError("Native comparison used different input tokens or request seeds")
        position = mismatch(ar["completion_ids"], draft["completion_ids"])
        if position is not None:
            divergences.append(dict(repeat=repeat, id=key, first_different_token=position))
    for t in totals.values():
        t["tokens_per_request_second"] = t["committed_tokens"] / t["request_seconds"]
        t["gpu_seconds_per_1000_tokens"] = 1000 / t["tokens_per_request_second"]
        t["mean_request_seconds"] = t["request_seconds"] / t["requests"]
    speedup = totals["draft"]["tokens_per_request_second"] / totals["qwen"]["tokens_per_request_second"]
    return dict(requests_per_arm=len(keys), totals=totals, greedy_pairs=len(keys) if law == "greedy" else 0,
                greedy_mismatches=divergences if law == "greedy" else [],
                same_seed_identical_strings=len(keys) - len(divergences), same_seed_compared_strings=len(keys),
                request_throughput_ratio_draft_over_qwen=None if law == "greedy" and divergences else speedup)


def prompts_for(model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    prompts = []
    for item in read_panel():
        tokens = list(tok.apply_chat_template(item["messages"], tokenize=True, return_dict=False,
                                              add_generation_prompt=True, enable_thinking=False))
        if not tokens or len(tokens) + CAP > 8192:
            raise ValueError(f"Invalid tokenized development prompt: {item['id']}")
        prompts.append((item["id"], item["source"], tokens))
    return prompts


def run_deepspec(args, identity, prompts, stream):
    import torch
    from . import native_deepspec_response as native
    from .acquire_released import checked_source, load_catalog
    from .reserve_response import qwen_response

    source = args.root / "sources/deepspec"
    checked_source(source, load_catalog()["sources"]["deepspec"])
    eos, temp = identity["eos"], identity["sampling_temperature"]
    method = "dflash-deepspec" if args.method == "dflash" else args.method
    engine = Eager(method, "draft", identity["model_path"], str(args.export), source, eos)
    try:
        def request(arm, prompt, seed):
            torch.cuda.manual_seed(seed)
            if arm == "qwen":
                def ar():
                    return qwen_response(engine.target, prompt, cap=CAP, mode=args.law, temperature=args.temperature,
                                         eos=frozenset(eos), generator=None)["completion_ids"], {}
                return timed_call(ar)
            return timed_call(lambda: native.generate(engine.engine, prompt, eos, temp))

        for repeat in range(REPEATS):
            for arm in ("qwen", "draft"):
                for key, _, prefix in prompts[-WARMUP:]:
                    request(arm, prefix, seed_for(-1, key, args.law))
            for index, prompt in enumerate(prompts):
                arms = ("draft", "qwen") if (repeat + index) % 2 else ("qwen", "draft")
                for arm in arms:
                    (tokens, counts), seconds = request(arm, prompt[2], seed_for(repeat, prompt[0], args.law))
                    emit(stream, response_row(arm, repeat, prompt, args.law, seconds, tokens, counts, eos))
    finally:
        engine.close()


def peagle_worker(args):
    import torch
    from vllm import SamplingParams
    identity = json.loads((args.out / "run.json").read_bytes())
    if device_uuid() != identity["gpu_uuid"]:
        raise ValueError("The reference and P-EAGLE workers must use the same GPU")
    path = args.work / f"{args.worker}-{args.repeat}.jsonl"
    audit = args.worker == "audit"
    arm = "qwen" if args.worker == "qwen" else "draft"
    eos = identity["eos"]
    panels = prompts_for(identity["model_path"])
    engine = Serving("ar" if arm == "qwen" else "draft", identity["model_path"], str(args.export), eos,
                     args.work / f"scheduler-{args.repeat}.jsonl" if audit else None)
    try:
        verify_peagle_runtime(engine, arm == "draft")

        def request(prompt, seed):
            engine.sampling = SamplingParams(**peagle_request_params(args.law, args.temperature, seed, eos))
            return timed_call(lambda: engine.generate(prompt, audit))

        for key, _, prefix in panels[-WARMUP:]:
            request(prefix, seed_for(-1, key, args.law))
        with path.open("x") as stream:
            for prompt in panels:
                (tokens, events), seconds = request(prompt[2], seed_for(args.repeat, prompt[0], args.law))
                if audit:
                    raw = account(events, tokens, eos, CAP)["totals"]
                    emit(stream, dict(id=prompt[0], repeat=args.repeat, completion_ids=tokens,
                                      proposed_tokens=raw["submitted"], accepted_tokens=raw["accepted_emitted"],
                                      accepted_before_cap=raw["accepted_before_stop"], verification_rounds=raw["verification_rounds"]))
                else:
                    emit(stream, response_row(arm, args.repeat, prompt, args.law, seconds, tokens, {}, eos))
    finally:
        engine.close()


def run_peagle(args, stream):
    # Each arm owns its vLLM worker pool. A fresh process releases all GPU memory between arms.
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        work = Path(scratch)
        for repeat in range(REPEATS):
            arms = ("qwen", "draft") if repeat == 0 else ("draft", "qwen")
            for worker in (*arms, "audit"):
                subprocess.run([sys.executable, "-m", "training.measure_native_responses", "--root", str(args.root),
                                "--method", args.method, "--law", args.law, "--temperature", str(args.temperature),
                                "--export", str(args.export), "--out", str(args.out), "--worker", worker,
                                "--repeat", str(repeat), "--work", str(work)], check=True)
            audit = {r["id"]: r for r in read_rows(work / f"audit-{repeat}.jsonl")}
            for arm in arms:
                for row in read_rows(work / f"{arm}-{repeat}.jsonl"):
                    if arm == "draft":
                        trace = audit.pop(row["id"])
                        if row["completion_ids"] != trace["completion_ids"]:
                            raise ValueError("Untimed P-EAGLE accounting replay differs from timed output")
                        row.update({k: trace[k] for k in COUNT_KEYS})
                    emit(stream, row)
            if audit:
                raise ValueError("Unmatched P-EAGLE audit rows")


def run(args):
    import torch
    from .acquire_released import load_catalog
    from . import native_deepspec_response, released_accounting, released_development, reserve_response, reserve_rollout, reserve_b, sampling_correction
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The native benchmark requires one allocated BF16 H100")
    allocated = os.environ.get("SLURM_GPUS_ON_NODE")
    if allocated and allocated != "1":
        raise ValueError("The native benchmark measures one GPU per request")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("Set a positive finite target temperature")
    run_dir = args.root / "study-local-round1" / f"{args.method}-s42"
    weights = verify_export(args.export, run_dir=run_dir, method=args.method)
    snapshot_file = args.root / "teacher-snapshot.json"
    snap = json.loads(snapshot_file.read_bytes())
    model = Path(snap["path"])
    if (snap["model_id"] != "Qwen/Qwen3-8B" or snap["revision"] != TARGET or model.name != TARGET
            or sha_file(snapshot_file) != weights["snapshot_sha256"]):
        raise ValueError("Selected native weights and teacher snapshot disagree")
    eos = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else list(eos)
    if not eos or any(type(t) != int for t in eos):
        raise ValueError("Missing Qwen stop token IDs")
    packages = ("torch", "transformers", "vllm", "speculators") if args.method == "peagle" else ("torch", "transformers")
    runtime = {name: version(name) for name in packages}
    build = peagle_build(runtime) if args.method == "peagle" else None
    if args.method != "peagle" and runtime["transformers"] != "5.10.2":
        raise ValueError("Use the pinned DeepSpec Transformers runtime")
    paths = [Path(m.__file__) for m in (native_deepspec_response, released_accounting, released_development,
                                         reserve_response, reserve_rollout, reserve_b, sampling_correction)]
    paths += [Path(__file__), Path(__file__).with_name("released_peagle_scheduler.py")]
    prompts = prompts_for(str(model))
    identity = dict(method=args.method, law=args.law, target_revision=TARGET, model_path=str(model),
                    snapshot_sha256=weights["snapshot_sha256"], candidate_sha256=weights["candidate_sha256"], checkpoint=weights["candidate"],
                    checkpoint_selection="lowest native objective on the fixed 128-turn validation panel",
                    serial_block_probability_check="unmeasured; parallel BF16 target conditionals can differ from serial Qwen",
                    comparison_scope="paired implementation speed; backend and verifier are recorded",
                    export_receipt_sha256=sha_file(args.export / RECEIPT), export_path=str(args.export),
                    target_temperature=args.temperature, sampling_temperature=0. if args.law == "greedy" else args.temperature,
                    top_k="disabled", top_p=1., min_p=0., penalties="none", seed=42, eos=eos,
                    panel_sha256=PANEL_SHA, cap=CAP, repeats=REPEATS, rows=len(prompts), warmup=WARMUP,
                    warmup_ids=[p[0] for p in prompts[-WARMUP:]], context_limit=8192, batch_size=1, gpu_count=1,
                    gpu_uuid=device_uuid(), gpu_model=torch.cuda.get_device_name(0), node=socket.gethostname(),
                    cuda_runtime=torch.version.cuda, slurm_job_id=os.environ.get("SLURM_JOB_ID"), runtime=runtime,
                    gpu_precision="bfloat16", runtime_build_sha256=build, source_files_sha256={p.name: sha_file(p) for p in paths},
                    deepspec_revision=load_catalog()["sources"]["deepspec"]["revision"] if args.method != "peagle" else None,
                    request_latency="synchronized wall seconds, complete batch-one response including prefill and decoding",
                    parity="exact token IDs including EOS for greedy; independent sample paths for stochastic",
                    proposed_tokens="all positions submitted to speculative verification, including cap/EOS overrun",
                    accepted_tokens="accepted draft proposals appearing in the emitted response, excluding bonus and correction",
                    verification_rounds="speculative verifier calls, excluding initial prefill",
                    throughput="sum of emitted tokens divided by sum of request seconds",
                    gpu_seconds="one allocated GPU times request wall seconds, excluding model loading, warmup and replay")
    if args.method == "peagle":
        identity.update(backend="patched vLLM V1 synchronous scheduler",
                        verifier="native standard rejection with deterministic one-hot greedy proposals",
                        paired_order="separate engines on the same device, reversed arm order on second repetition",
                        accounting="per-request replay on an untimed instrumented scheduler, token-identical to timed output")
    else:
        identity.update(backend="DeepSpec Qwen3 eager SDPA; shared Qwen target for reference and drafter",
                        verifier=("native greedy" if args.law == "greedy" else
                                  "vectorized DeepSpec adapter: matched FP32 categorical weights, parallel prefix rejection and normalized residual correction"),
                        paired_order="alternating arm order by prompt and repetition",
                        accounting="native proposal counts and native visible-output boundaries")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "run.json", identity)
    path = args.out / "responses.jsonl"
    with path.open("x") as stream:
        if args.method == "peagle":
            run_peagle(args, stream)
        else:
            run_deepspec(args, identity, prompts, stream)
    summary = summarize(read_rows(path), args.law, [p[0] for p in prompts])
    write_json(args.out / "summary.json", summary)
    if summary["greedy_mismatches"]:
        raise RuntimeError(f"{len(summary['greedy_mismatches'])} greedy paired responses diverged; see summary.json")
    files = {name: sha_file(args.out / name) for name in ("run.json", "responses.jsonl", "summary.json")}
    write_json(args.out / "complete.json", dict(status="passed", method=args.method, law=args.law,
               export_receipt_sha256=identity["export_receipt_sha256"], gpu_uuid=identity["gpu_uuid"], files=files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--law", required=True, choices=("greedy", "stochastic"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--worker", choices=("qwen", "draft", "audit"), help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, choices=range(REPEATS), help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.out = args.out.resolve()
    args.export = (args.export or args.root / "study-local-round1" / f"{args.method}-s42" / "export").resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_V2_MODEL_RUNNER="0")
    if args.worker:
        if args.method != "peagle" or args.repeat is None or args.work is None:
            parser.error("The isolated worker requires a P-EAGLE repeat and work directory")
        peagle_worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
