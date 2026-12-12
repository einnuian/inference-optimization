"""Replay a recorded greedy mismatch and inspect identical-prefix counterfactuals."""
from __future__ import annotations

import argparse
import copy
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .candidate_retention import sha_file, write_json
from .measure_reserve_responses import load_drafter, target_projection_math
from .qualify_released import mismatch
from .released_development import device_uuid
from .reserve_teacher import QwenBranchTeacher
from . import sampling_correction


def select_pair(path, prompt_id=None, repeat=0):
    pairs = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["mode"] == "greedy" and row["repeat"] == repeat:
            pairs.setdefault(row["id"], {})[row["arm"]] = row
    candidates = []
    for key, pair in pairs.items():
        if prompt_id is not None and key != prompt_id:
            continue
        if set(pair) != {"qwen", "reserve"}:
            raise ValueError(f"Incomplete recorded pair: {key}")
        qwen, reserve = pair["qwen"], pair["reserve"]
        if qwen["prompt_ids"] != reserve["prompt_ids"] or qwen["seed"] != reserve["seed"]:
            raise ValueError(f"Recorded pair has different inputs: {key}")
        at = mismatch(qwen["completion_ids"], reserve["completion_ids"])
        if at is not None:
            candidates.append((at, key, pair))
    if not candidates:
        raise ValueError("No matching recorded greedy mismatch exists")
    # The earliest output divergence minimizes the diagnostic prefix.
    at, key, pair = min(candidates, key=lambda item: (item[0], item[1]))
    return key, at, pair


def cache_pairs(cache):
    if cache is None:
        return []
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(cache)


def cache_difference(left, right):
    a, b = cache_pairs(left), cache_pairs(right)
    result = {"left_layers": len(a), "right_layers": len(b), "layers": []}
    for index, (x, y) in enumerate(zip(a, b)):
        row = {"layer": index}
        for name, u, v in zip(("keys", "values"), x, y):
            equal_shape = u.shape == v.shape
            row[name] = {"left_shape": list(u.shape), "right_shape": list(v.shape),
                         "max_abs_difference": float((u.float() - v.float()).abs().max()) if equal_shape else None}
        result["layers"].append(row)
    return result


def top_two(logits):
    row = logits.detach().float().reshape(-1)
    best = int(row.argmax())
    ids = [best]
    if row.numel() > 1:
        remaining = row.clone()
        remaining[best] = -torch.inf
        ids.append(int(remaining.argmax()))
    values = row[ids]
    return {"argmax_id": best, "top_ids": ids, "top_logits": values.tolist(),
            "top_tie_count": int((row == row[best]).sum()),
            "top_margin": float(values[0] - values[1]) if len(ids) == 2 else None}


def logit_difference(left, right):
    return {"argmax_equal": int(left.argmax()) == int(right.argmax()),
            "max_abs_difference": float((left.float() - right.float()).abs().max())}


def record_future_token_control(report, target, tokens, row, before, block):
    """Check the selected row while keeping its prefix, cache and block width fixed."""
    future = tokens[row + 1:]
    control = {"changed_tokens": len(future), "verifier_row": row}
    report["future_token_control"] = control
    if not future:
        control["status"] = "untested_no_future_tokens"
        return

    changed = tokens[:row + 1] + [(token + 1) % target.config.vocab_size for token in future]
    perturbed = from_same_cache(target, changed, before, serial=False)
    logits = logit_difference(block["native"][row], perturbed["native"][row])
    hidden_delta = float((block["hidden"][row].float() - perturbed["hidden"][row].float()).abs().max())
    logit_delta = logits["max_abs_difference"]
    if not math.isfinite(logit_delta) or not math.isfinite(hidden_delta):
        status = "nonfinite_future_token_control"
    elif logit_delta != 0 or hidden_delta != 0 or not logits["argmax_equal"]:
        status = "potential_future_token_dependency"
    else:
        status = "passed"
    # JSON null identifies a nonfinite measurement in the saved evidence.
    logits["max_abs_difference"] = logit_delta if math.isfinite(logit_delta) else None
    control.update(status=status, input_ids=changed, logits=logits,
                   hidden_max_abs_difference=hidden_delta if math.isfinite(hidden_delta) else None)
    if status != "passed":
        report["status"] = status


@torch.inference_mode()
def project_fp32(target, states, chunk=4096):
    """Project the same hidden states with FP32 weights and TF32 disabled, in vocabulary chunks."""
    head = target.get_output_embeddings()
    with target_projection_math("fp32", "fp32"):
        x = states.float()
        rows = []
        for start in range(0, head.weight.shape[0], chunk):
            bias = None if head.bias is None else head.bias[start:start + chunk].float()
            rows.append(F.linear(x, head.weight[start:start + chunk].float(), bias))
        return torch.cat(rows, dim=-1)


@torch.inference_mode()
def from_same_cache(target, token_ids, before, *, serial, last_only=False):
    """Evaluate supplied tokens while keeping the caller's cache unchanged."""
    device = target.get_input_embeddings().weight.device
    cache = copy.deepcopy(before)
    ids = torch.as_tensor(token_ids, device=device, dtype=torch.long)
    hidden, logits = [], []
    if serial or last_only:
        def capture(module, args, output):
            hidden.append(output.last_hidden_state[0, -1:].detach().clone())
        handle = target.model.register_forward_hook(capture)
        try:
            chunks = [ids] if last_only else ids
            for token in chunks:
                result = target(input_ids=token.view(1, -1), past_key_values=cache,
                                use_cache=True, logits_to_keep=1, return_dict=True)
                cache = result.past_key_values
                logits.append(result.logits[0, -1:].float())
        finally:
            handle.remove()
    else:
        result = target.model(input_ids=ids.view(1, -1), past_key_values=cache,
                              use_cache=True, return_dict=True)
        states = result.last_hidden_state[0]
        hidden.append(states.detach().clone())
        logits.append(target.get_output_embeddings()(states).float())
    states = torch.cat(hidden)
    return {"hidden": states, "native": torch.cat(logits), "fp32_head": project_fp32(target, states)}


class CaptureTeacher(QwenBranchTeacher):
    """Retain one candidate round at a time near the selected output position."""
    def __init__(self, target, config, prompt_length, output_index):
        super().__init__(target, config)
        self.prompt_length = prompt_length
        self.output_index = output_index
        self.captured = None
        self.capture_states = False

    def _forward(self, ids, prefill):
        states, features = super()._forward(ids, prefill)
        if self.capture_states:
            self.captured["hidden"] = states.detach().clone()
        return states, features

    def verify(self, anchor, proposals):
        offset = self.anchor_position - (self.prompt_length - 1)
        self.capture_states = offset <= self.output_index <= offset + len(proposals)
        if self.capture_states:
            self.captured = {"before": copy.deepcopy(self.cache), "output_offset": offset,
                             "anchor_position": self.anchor_position, "anchor": anchor,
                             "proposals": proposals.tolist()}
        logits = super().verify(anchor, proposals)
        if self.capture_states:
            self.captured["logits"] = logits.detach().clone()
        self.capture_states = False
        return logits


@torch.inference_mode()
def replay_qwen_evidence(target, original_response, prompt, options, output_index, cache_position):
    """Capture the ordinary path's exact forward call, logits, hidden row and committed cache."""
    evidence, hidden = {}, []
    call = 0

    def capture_hidden(module, args, output):
        hidden[:] = [output.last_hidden_state[0, -1:].detach().clone()]

    def capture_output(module, args, output):
        nonlocal call
        length = len(prompt) + call
        if "cache" not in evidence and length >= cache_position:
            evidence["cache"] = copy.deepcopy(output.past_key_values)
            evidence["cache"].crop(cache_position)
        if call == output_index:
            evidence["native"] = output.logits[0, -1].float().clone()
            evidence["hidden"] = hidden[0]
        call += 1

    handles = [target.model.register_forward_hook(capture_hidden), target.register_forward_hook(capture_output)]
    try:
        evidence["response"] = original_response(target, prompt, **options)
    finally:
        for handle in handles:
            handle.remove()
    if "native" not in evidence:
        raise ValueError("Ordinary replay ended before the selected mismatch")
    evidence["fp32_head"] = project_fp32(target, evidence["hidden"])[0]
    return evidence


def same_rounds(left, right):
    fields = ("round", "accepted", "reached", "proposed", "committed", "corrections", "bonuses")
    return len(left) == len(right) and all(
        all(a[k] == b[k] for k in fields) for a, b in zip(left, right))


def recorded_first_token_options(identity, response):
    policy = identity.get("first_token_policy", {}).get("reserve")
    mode = response.get("first_token_mode", policy)
    if mode is None and policy is None and response.get("initial_target_tokens", 0) == 0:
        # Releases that predate direct prefill always draft the first token and
        # their reserve_response function has no first_token_mode argument.
        return {}
    if mode not in {"direct", "speculative"} or (policy is not None and policy != mode):
        raise ValueError("Inconsistent recorded first-token policy")
    if response.get("initial_target_tokens") != int(mode == "direct"):
        raise ValueError("Initial target count disagrees with the recorded first-token policy")
    return {"first_token_mode": mode}


def replay_environment(identity):
    recorded = identity.get("target_output_heads", {}).get("matmul")
    current = {"effective_precision": torch.get_float32_matmul_precision(),
               "effective_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
               "cublas_tf32_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")}
    if recorded is not None:
        for key, value in current.items():
            if key not in recorded:
                raise ValueError(f"Recorded matmul metadata is missing {key}")
            if recorded[key] != value:
                raise ValueError(f"Replay {key} is {value!r}; recorded value is {recorded[key]!r}")
    if current["cublas_tf32_override"] == "1":
        raise ValueError("The FP32 counterfactual requires the cuBLAS TF32 override disabled")
    actual_uuid = device_uuid()
    original_uuid = identity.get("gpu_uuid")
    return {"gpu_uuid": actual_uuid, "original_gpu_uuid": original_uuid,
            "same_gpu_uuid": actual_uuid == original_uuid if original_uuid is not None else None,
            "recorded_matmul": recorded, "replay_matmul": current}


def emitted_kind(rounds, index, *, initial_target_tokens=0):
    if index < initial_target_tokens:
        raise ValueError("The direct first token precedes verifier rounds")
    offset = initial_target_tokens
    for round_index, row in enumerate(rounds):
        if index < offset + row["committed"]:
            within = index - offset
            kind = "accepted" if within < row["accepted"] else "correction" if row["corrections"] else "bonus"
            return {"round_index_zero_based": round_index, "phase": row["round"],
                    "output_offset": offset, "verifier_row": within, "token_origin": kind, **row}
        offset += row["committed"]
    raise ValueError("Mismatch lies outside emitted reserve tokens")


def load_original_response(source, identity):
    path = source / "training/reserve_response.py"
    expected = identity["benchmark_source_sha256"]
    for file in (path, Path(sampling_correction.__file__)):
        if sha_file(file) != expected[file.name]:
            raise ValueError(f"Original inference source differs: {file}")
    spec = importlib.util.spec_from_file_location("training._original_response_diagnostic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM
    identity_path = args.run or args.responses.with_name("run.json")
    identity = json.loads(identity_path.read_text())
    snapshot = json.loads(args.teacher_snapshot.read_text())
    summary_path = args.responses.with_name("summary.json")
    if summary_path.exists():
        expected_responses = json.loads(summary_path.read_text())["responses_sha256"]
        if sha_file(args.responses) != expected_responses:
            raise ValueError("Recorded response bytes differ from their summary")
    runtime = {package: version(package) for package in ("torch", "transformers")}
    if runtime != identity["runtime"] or snapshot["revision"] != identity["target_revision"]:
        raise ValueError("Runtime or target revision differs from the recorded run")
    if sha_file(args.teacher_snapshot) != identity["target_snapshot_sha256"]:
        raise ValueError("Target snapshot identity differs from the recorded run")
    checkpoint = Path(identity["checkpoint"])
    if sha_file(checkpoint) != identity["checkpoint_sha256"]:
        raise ValueError("Checkpoint bytes differ from the recorded run")
    if identity["target_dtype"] != "bfloat16" or identity["attention"] != "sdpa":
        raise ValueError("This diagnostic supports the recorded BF16 SDPA path")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable CUDA GPU")
    environment = replay_environment(identity)
    original = load_original_response(args.original_source, identity)
    key, recorded_at, pair = select_pair(args.responses, args.prompt_id, args.repeat)
    first_options = recorded_first_token_options(identity, pair["reserve"])
    initial_tokens = pair["reserve"].get("initial_target_tokens", 0)
    heads = identity.get("target_output_heads", {})
    if any(heads.get(key, "native") != "native" for key in ("ordinary_serial", "reserve_verifier")):
        raise ValueError("This diagnostic requires native reference and verifier output heads")
    prompt = pair["qwen"]["prompt_ids"]
    device = torch.device("cuda", 0)
    draft, checkpoint_identity = load_drafter(checkpoint, snapshot["revision"], runtime, device)
    target = AutoModelForCausalLM.from_pretrained(snapshot["path"], local_files_only=True,
                trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    target.eval().requires_grad_(False)
    seed = pair["qwen"]["seed"]

    def options():
        return dict(cap=identity["max_new_tokens"], mode="greedy", temperature=identity["temperature"],
                    eos=frozenset(identity["eos"]), generator=torch.Generator(device=device).manual_seed(seed))

    def replay_reserve(teacher):
        return original.reserve_response(draft, teacher, prompt, **first_options, **options())

    qwen = original.qwen_response(target, prompt, **options())
    reserve = replay_reserve(QwenBranchTeacher(target, draft.c))
    actual_at = mismatch(qwen["completion_ids"], reserve["completion_ids"])
    report = {"prompt_id": key, "repeat": args.repeat, "seed": seed, **environment,
              "first_token_mode": first_options.get("first_token_mode", "speculative"),
              "initial_target_tokens": initial_tokens,
              "recorded_divergence_zero_based": recorded_at, "replay_divergence_zero_based": actual_at,
              "gpu_model": torch.cuda.get_device_name(device), "original_gpu_model": identity["gpu_model"],
              "same_gpu_model": torch.cuda.get_device_name(device) == identity["gpu_model"],
              "checkpoint_sha256": identity["checkpoint_sha256"], "checkpoint_update": checkpoint_identity["update"],
              "runtime": runtime, "original_run_sha256": sha_file(identity_path),
              "responses_sha256": sha_file(args.responses), "diagnostic_source_sha256": sha_file(Path(__file__)),
              "ordinary_reproduces_record": qwen["completion_ids"] == pair["qwen"]["completion_ids"],
              "reserve_reproduces_record": reserve["completion_ids"] == pair["reserve"]["completion_ids"],
              "ordinary_replay_ids": qwen["completion_ids"], "reserve_replay_ids": reserve["completion_ids"],
              "scope": "Untimed greedy diagnostic. Counterfactuals identify numerical differences without assigning a cause."}
    report["reserve_rounds_reproduce_record"] = same_rounds(reserve["rounds"], pair["reserve"]["rounds"])
    if not all(report[key] for key in ("ordinary_reproduces_record", "reserve_reproduces_record",
                                       "reserve_rounds_reproduce_record")) or actual_at != recorded_at:
        report["status"] = "original_replay_changed"
        write_json(args.out, report)
        return report
    if actual_at is None or actual_at >= min(len(qwen["completion_ids"]), len(reserve["completion_ids"])):
        report["status"] = "no_token_mismatch_to_trace"
        write_json(args.out, report)
        return report
    if actual_at < initial_tokens:
        report.update(status="direct_prefill_divergence", shared_prefix_ids=prompt,
                      ordinary_token=qwen["completion_ids"][actual_at], reserve_token=reserve["completion_ids"][actual_at])
        write_json(args.out, report)
        return report
    capture = CaptureTeacher(target, draft.c, len(prompt), actual_at)
    traced = replay_reserve(capture)
    report["traced_reserve_reproduces_replay"] = traced["completion_ids"] == reserve["completion_ids"]
    report["traced_reserve_rounds_reproduce_replay"] = same_rounds(traced["rounds"], reserve["rounds"])
    if (not report["traced_reserve_reproduces_replay"]
            or not report["traced_reserve_rounds_reproduce_replay"] or capture.captured is None):
        report["status"] = "instrumented_replay_changed"
        write_json(args.out, report)
        return report
    point = capture.captured
    round_record = emitted_kind(traced["rounds"], actual_at, initial_target_tokens=initial_tokens)
    if round_record["output_offset"] != point["output_offset"]:
        raise RuntimeError("Captured cache and mismatching output belong to different rounds")
    j = actual_at - point["output_offset"]
    prefix = prompt + qwen["completion_ids"][:actual_at]
    report.update(status="traced", shared_prefix_ids=prefix, round=round_record,
                  anchor_id=point["anchor"], anchor_position=point["anchor_position"],
                  proposal_ids=point["proposals"], ordinary_token=qwen["completion_ids"][actual_at],
                  reserve_token=reserve["completion_ids"][actual_at])
    tokens = [point["anchor"]] + point["proposals"]
    if prefix[point["anchor_position"]:] != tokens[:j + 1]:
        raise RuntimeError("Captured verifier inputs differ from the common emitted prefix")
    block = from_same_cache(target, tokens, point["before"], serial=False)
    serial = from_same_cache(target, tokens, point["before"], serial=True)
    ordinary = replay_qwen_evidence(target, original.qwen_response, prompt, options(), actual_at,
                                    point["anchor_position"])
    report["traced_ordinary_reproduces_replay"] = ordinary["response"]["completion_ids"] == qwen["completion_ids"]
    if not report["traced_ordinary_reproduces_replay"]:
        report["status"] = "instrumented_ordinary_replay_changed"
        write_json(args.out, report)
        return report
    ordinary_block = from_same_cache(target, tokens, ordinary["cache"], serial=False)
    ordinary_serial = from_same_cache(target, tokens, ordinary["cache"], serial=True)
    fresh = from_same_cache(target, prefix, None, serial=False, last_only=True)
    report["cache_comparison_reserve_vs_ordinary"] = cache_difference(point["before"], ordinary["cache"])
    variants = {"original_verifier": {"native": point["logits"][j],
                    "fp32_head": project_fp32(target, point["hidden"])[j]},
                "original_verifier_single_row_head": {
                    "native": target.get_output_embeddings()(point["hidden"][j:j+1])[0].float(),
                    "fp32_head": project_fp32(target, point["hidden"][j:j+1])[0]},
                "same_cache_block": {name: block[name][j] for name in ("native", "fp32_head")},
                "same_cache_serial": {name: serial[name][j] for name in ("native", "fp32_head")},
                "ordinary_serial": {name: ordinary[name] for name in ("native", "fp32_head")},
                "ordinary_cache_block": {name: ordinary_block[name][j] for name in ("native", "fp32_head")},
                "ordinary_cache_serial": {name: ordinary_serial[name][j] for name in ("native", "fp32_head")},
                "fresh_full_prefix": {name: fresh[name][-1] for name in ("native", "fp32_head")}}
    report["conditionals"] = {name: {precision: top_two(row) for precision, row in values.items()}
                              for name, values in variants.items()}
    observed = [report["ordinary_token"], report["reserve_token"]]
    report["observed_token_logits"] = {
        name: {precision: {str(token): float(row[token]) for token in observed}
               for precision, row in values.items()} for name, values in variants.items()}
    report["comparisons"] = {
        "same_hidden_native_block_vs_single_row_head": logit_difference(
            variants["original_verifier"]["native"], variants["original_verifier_single_row_head"]["native"]),
        "block_reproduces_original": logit_difference(block["native"][j], point["logits"][j]),
        "same_cache_block_vs_serial": logit_difference(block["native"][j], serial["native"][j]),
        "same_cache_block_vs_serial_fp32_head": logit_difference(block["fp32_head"][j], serial["fp32_head"][j]),
        "block_with_reserve_vs_ordinary_cache": logit_difference(block["native"][j], ordinary_block["native"][j]),
        "ordinary_cache_block_vs_serial": logit_difference(ordinary_block["native"][j], ordinary_serial["native"][j]),
        "ordinary_cache_serial_reproduces_ordinary": logit_difference(ordinary_serial["native"][j], ordinary["native"]),
        "serial_with_reserve_cache_vs_ordinary": logit_difference(serial["native"][j], ordinary["native"]),
        "same_cache_hidden_max_abs_difference": float((block["hidden"][j].float() - serial["hidden"][j].float()).abs().max())}
    record_future_token_control(report, target, tokens, j, point["before"], block)
    report["fp32_head_definition"] = "Identical hidden states and rounded stored weights, FP32 vocabulary chunks of 4096, TF32 disabled."
    write_json(args.out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--run", type=Path, help="Default: run.json beside responses")
    parser.add_argument("--teacher-snapshot", type=Path, required=True)
    parser.add_argument("--original-source", type=Path, required=True,
                        help="Frozen source-release directory used by the recorded benchmark")
    parser.add_argument("--prompt-id")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new diagnostic output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(args)
    print(json.dumps({key: result[key] for key in ("status", "prompt_id", "replay_divergence_zero_based")}))


if __name__ == "__main__":
    main()
