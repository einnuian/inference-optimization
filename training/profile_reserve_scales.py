"""Inspect real Qwen and B activation scales before the training pilot, without updating weights."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import math
import os
from uuid import UUID
from pathlib import Path

import torch

from .candidate_retention import sha_file, write_json
from .released_development import device_uuid
from .regenerated_rows import RegeneratedRows
from .reserve_b import ReserveB, ReserveConfig
from .reserve_rollout import train_cycle
from .reserve_teacher import QwenBranchTeacher


def tensor_stats(tensor):
    """Use every value for RMS/max and a fixed bounded sample for the absolute-value quantile."""
    with torch.no_grad():
        values = tensor.detach().float().reshape(-1)
        if not values.numel():
            return {"shape": list(tensor.shape), "elements": 0}
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError("The activation-scale diagnostic encountered a nonfinite value")
        stride = max(1, math.ceil(values.numel() / 65536))
        sample = values[::stride].abs()
        return {"shape": list(tensor.shape), "elements": values.numel(),
                "rms": float(torch.linalg.vector_norm(values.double()) / math.sqrt(values.numel())), "max_abs": float(values.abs().max()),
                "sample_abs_p999": float(torch.quantile(sample, .999)),
                "quantile_sample_elements": sample.numel(), "quantile_sample_stride": stride}


def profile_cycle(model, teacher, prompt, *, seed, mode, eos, max_new_tokens=32):
    events, handles = [], []
    phase = {"name": "prefill"}

    def record(name, value):
        events.append({"phase": phase["name"], "tensor": name, **tensor_stats(value)})

    def observe(name):
        def hook(module, inputs, output):
            record(name, output[0] if isinstance(output, tuple) else output)
        return hook

    def begin_phase(module, args):
        view, anchor, position, number = args[:4]
        phase["name"] = ("F", "R1", "R2", "R3")[number]
        if view.last_clean is not None:
            record("clean_feature_blend", model.blend(view.last_clean))
        record("position_offsets", model.offsets[:model.c.active if number == 3 else model.c.states])
        if len(args) > 4 and args[4] is not None:
            history = args[4]
            record("previous_bank", history.bank)
            if history.rejected_features is not None:
                record("rejected_feature_blend", model.blend(history.rejected_features))

    handles.append(model.register_forward_pre_hook(begin_phase))
    handles.append(model.register_forward_hook(observe("bank")))
    for name in ("anchor_input", "clean_input", "rejected_input", "overlap", "gate", "head.project"):
        module = model.get_submodule(name)
        handles.append(module.register_forward_hook(observe(name + ".output")))
    handles.append(teacher.target.get_input_embeddings().register_forward_hook(observe("target_embedding")))
    handles.append(teacher.backbone.norm.register_forward_hook(observe("target_final_norm")))
    first = len(teacher.layers) - model.c.taps
    for number, layer in enumerate(teacher.layers[-model.c.taps:], first):
        handles.append(layer.register_forward_hook(observe(f"target_layer_{number}.output")))
    model.zero_grad(set_to_none=True)
    try:
        with torch.autocast(teacher.device.type, dtype=torch.bfloat16):
            cycle = train_cycle(model, teacher, prompt,
                                generator=torch.Generator(device=teacher.device).manual_seed(seed),
                                mode=mode, eos=eos, max_new_tokens=max_new_tokens)
        cycle.loss.backward()
        norms, trained, absent = {}, {}, {}
        for name, parameter in model.named_parameters():
            group = name.split(".")[0]
            if parameter.grad is None:
                absent[group] = absent.get(group, 0) + parameter.numel()
                continue
            gradient = parameter.grad.detach().float()
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError(f"Nonfinite gradient for {name}")
            norms[group] = norms.get(group, 0.) + float(torch.linalg.vector_norm(gradient.double())) ** 2
            trained[group] = trained.get(group, 0) + parameter.numel()
        result = {"activation_events": events, "loss": float(cycle.loss.detach()), "loss_rows": cycle.loss_rows,
                  "accepted": cycle.accepted, "reached": cycle.reached, "queries": cycle.queries,
                  "pre_clip_gradient_l2": {k: math.sqrt(v) for k, v in norms.items()},
                  "parameters_with_gradient": trained, "parameters_without_gradient": absent,
                  "emitted_tokens": cycle.emitted}
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        teacher.finish()
    return result


def panel(rows, count, max_prefix):
    if count < 1 or not 2 <= max_prefix <= 8160:
        raise ValueError("Invalid diagnostic panel size or prefix limit")
    eligible = []
    for index in range(len(rows)):
        row = rows[index]
        if 2 <= len(row["prompt_ids"]) <= max_prefix:
            cut = min(len(row["completion_ids"]) // 2, max_prefix - len(row["prompt_ids"]))
            eligible.append((len(row["prompt_ids"]) + cut, row["id"], index, cut))
    if not eligible:
        raise ValueError("The generation export has no eligible diagnostic prefixes")
    eligible.sort()
    count = min(count, len(eligible))
    selected = [eligible[round(i * (len(eligible) - 1) / (count - 1))] for i in range(count)] if count > 1 else [eligible[len(eligible) // 2]]
    return selected, len(eligible)


def allocation():
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The diagnostic requires one visible BF16-capable H100")
    name = torch.cuda.get_device_name(0)
    job_id = os.environ.get("SLURM_JOB_ID")
    if "H100" not in name or not job_id:
        raise RuntimeError("The diagnostic requires an allocated H100 and Slurm job ID")
    return {"gpu": name, "visible_devices": 1, "gpu_uuid": device_uuid(), "job_id": job_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--teacher-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turns", type=int, default=16)
    parser.add_argument("--max-prefix", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if args.turns < 1 or not 2 <= args.max_prefix <= 8160:
        parser.error("Use positive turn count and a prefix limit from 2 through 8160 tokens")
    gpu = allocation()
    snapshot = json.loads(args.teacher_snapshot.read_text())
    if snapshot["model_id"] != "Qwen/Qwen3-8B" or Path(snapshot["path"]).name != snapshot["revision"]:
        raise ValueError("The scale diagnostic requires the frozen Qwen3-8B package")
    from transformers import AutoModelForCausalLM
    rows = RegeneratedRows(args.rows, split="train", revision=snapshot["revision"])
    cfg = ReserveConfig()
    selected, eligible = panel(rows, args.turns, args.max_prefix)
    sources = ("profile_reserve_scales.py", "reserve_b.py", "reserve_rollout.py", "reserve_teacher.py", "regenerated_rows.py")
    result = {"status": "passed", **gpu, "requested_turns": args.turns, "eligible_turns": eligible,
              "selected_turns": len(selected), "max_prefix": args.max_prefix, "scope": "Initial-weight activation and gradient diagnostic; timings are excluded from performance claims.",
              "teacher_revision": snapshot["revision"], "rows_sha256": rows.sha256,
              "architecture": asdict(cfg), "seed": args.seed,
              "cuda_runtime": torch.version.cuda,
              "runtime": {k: version(k) for k in ("torch", "transformers")},
              "source_sha256": {name: sha_file(Path(__file__).with_name(name)) for name in sources},
              "quantile_rule": "Every ceil(elements/65536)-th flattened value; RMS and maximum use all elements.",
              "turns": []}
    if args.output.exists():
        prior = json.loads(args.output.read_text())
        stable = ("status", "teacher_revision", "rows_sha256", "architecture", "seed", "runtime",
                  "source_sha256", "selected_turns", "eligible_turns", "requested_turns", "max_prefix")
        aligned = [(v["id"], v["cut"], v["prefix_tokens"]) for v in prior["turns"]]
        if (any(result[k] != prior[k] for k in stable) or prior.get("visible_devices") != 1
                or not prior["job_id"] or "H100" not in prior["gpu"] or not UUID(prior["gpu_uuid"]).int
                or aligned != [(identifier, cut, length) for length, identifier, _, cut in selected]):
            raise ValueError("Existing scale measurements differ from the registered run or selected turns")
        rows.close()
        return
    torch.manual_seed(args.seed)
    target = AutoModelForCausalLM.from_pretrained(snapshot["path"], torch_dtype=torch.bfloat16,
                 attn_implementation="sdpa", local_files_only=True, trust_remote_code=False).to("cuda")
    teacher = QwenBranchTeacher(target, cfg)
    model = ReserveB(cfg).to(teacher.device).train()
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = target.config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    try:
        for number, (length, identifier, index, cut) in enumerate(selected):
            row = rows[index]
            prompt = row["prompt_ids"] + row["completion_ids"][:cut]
            mode = "greedy" if number % 2 == 0 else "stochastic"
            details = profile_cycle(model, teacher, prompt, seed=args.seed + number, mode=mode, eos=eos)
            result["turns"].append({"id": identifier, "cut": cut, "prefix_tokens": length, "mode": mode, **details})
            print(json.dumps({"event": "profiled", "id": identifier, "prefix_tokens": length,
                              "accepted": details["accepted"]}), flush=True)
    finally:
        rows.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
