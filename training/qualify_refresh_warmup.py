"""Qualify a real B refresh update or two synthetic 8192-token updates on one H100."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from uuid import UUID

from .qualify_h100 import digest, stage_lock, write_json
from .regenerated_rows import validate_turn


CAPS = (8, 32, 128)


def material(directory, revision, case):
    manifest = json.loads((directory / "manifest.json").read_text())
    if "core" in manifest:
        if (manifest["core"]["target_revision"] != revision or manifest["rung"] != "10k"
                or manifest["coverage_status"] != "registered-native-protocol"):
            raise ValueError("Refresh qualification requires a verified, screened 10K pilot")
        path = directory / "train.jsonl"
    else:
        identity = manifest["identity"]
        if identity.get("revision") != revision or identity.get("split") != "train":
            raise ValueError("Qualification requires a pinned, regenerated train export")
        path = directory / "turns.jsonl"
    if digest(path) != manifest["files"][path.name]:
        raise ValueError("Generated file SHA-256 differs from the immutable manifest")
    minimum = max(CAPS) if case == "real" else 1
    with path.open("rb") as handle:
        for line in handle:
            row = validate_turn(json.loads(line), split="train", revision=revision)
            if len(row["completion_ids"]) >= minimum:
                return row, hashlib.sha256(line).hexdigest()
    raise ValueError(f"Supply a regenerated train export with at least one {minimum}-token answer")


def workload(row, case):
    if case == "real":
        return row
    from .profile_training_window import repeat_ids
    return {"id": row["id"], "prompt_ids": repeat_ids(row["prompt_ids"], 4096),
            "completion_ids": repeat_ids(row["completion_ids"], 4096)}


def check_update(event, anchors, length, update):
    work = event["work"]
    if event["observed_teacher_input_lengths"] != [length] or work["teacher_token_rows"] != length:
        raise RuntimeError("The clean turn did not traverse the expected teacher context exactly once")
    if (work["teacher_backbone_calls"] != 1 or work["anchors"] != anchors
            or sorted(set(event["anchor_cuts"])) != sorted(event["anchor_cuts"])
            or len(event["anchor_cuts"]) != anchors or len(event["anchor_widths"]) != anchors
            or any(not 1 <= w <= 7 for w in event["anchor_widths"])
            or sum(event["anchor_widths"]) != work["supervised_prediction_rows"]):
        raise RuntimeError("The observer did not see the required number of distinct anchor cuts")
    if not (anchors <= work["supervised_prediction_rows"] <= 7 * anchors
            and event["adam_step"] == update and event["changed_weight_values"] > 0
            and math.isfinite(event["kl"]) and math.isfinite(event["grad_norm"]) and event["grad_norm"] > 0):
        raise RuntimeError("The measured KL, gradient, weights or optimizer state failed qualification")
    if not all(math.isfinite(event[k]) and event[k] > 0 for k in ("seconds", "supervised_rows_per_second")):
        raise RuntimeError("The measured update time or prediction throughput is invalid")
    expected_rate = work["supervised_prediction_rows"] / event["seconds"]
    if not math.isclose(expected_rate, event["supervised_rows_per_second"], rel_tol=1e-8):
        raise RuntimeError("Prediction throughput differs from the measured scored rows and duration")
    if not 0 < event["peak_allocated_bytes"] <= event["peak_reserved_bytes"] <= event["device_bytes"]:
        raise RuntimeError("Inconsistent CUDA peak allocation evidence")


def gpu_uuid(value):
    raw = str(value).removeprefix("GPU-")
    parsed = UUID(raw)
    if not parsed.int:
        raise ValueError("Invalid zero GPU UUID")
    return str(parsed)


def check_receipt(record, identity, length):
    if record.get("status") != "passed" or record.get("identity") != identity:
        raise ValueError("Stored warmup qualification has different inputs, status or code")
    if (not record.get("job_id") or record.get("visible_devices") != 1 or "H100" not in record.get("gpu", "")):
        raise ValueError("Qualification lacks the expected single-H100 allocation")
    gpu_uuid(record["uuid"])
    iterations = 2 if identity["case"] == "window" else 1
    updates = record.get("updates", [])
    if [event.get("iteration") for event in updates] != list(range(1, iterations + 1)):
        raise ValueError("Qualification lacks the required optimizer iterations")
    for i, event in enumerate(updates, start=1):
        check_update(event, identity["anchors"], length, i)


def measure(snapshot, row, case, anchors, stop):
    import torch
    from transformers import AutoModelForCausalLM
    from .reserve_b import ReserveB, ReserveConfig
    from .reserve_teacher import QwenBranchTeacher
    from .refresh_warmup import distill_turn

    device = torch.device("cuda", 0)
    if (torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or "H100" not in torch.cuda.get_device_name(device)):
        raise RuntimeError("Warmup qualification requires a BF16-capable NVIDIA H100")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Warmup qualification requires a scheduler allocation")
    info = torch.cuda.get_device_properties(device)
    try:
        identifier = gpu_uuid(getattr(info, "uuid", ""))
    except ValueError:
        nvml_ids = torch.cuda._raw_device_uuid_nvml()
        if not nvml_ids:
            raise RuntimeError("No usable H100 UUID in the CUDA or NVML inventory")
        identifier = gpu_uuid(nvml_ids[torch.cuda._get_nvml_device_index(device)])
    torch.manual_seed(42)
    target = AutoModelForCausalLM.from_pretrained(snapshot["path"], local_files_only=True,
        trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model = ReserveB(ReserveConfig()).to(device)
    teacher = QwenBranchTeacher(target, model.c)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = target.config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    # Repeating a material answer can insert its stop token inside the artificial
    # long answer. Every repeated token functions as a plain token for this stress test.
    if case == "window":
        eos = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, betas=(.9,.95),
                                  weight_decay=.01, fused=True)
    calls = []
    def observe(module, args, kwargs):
        ids = kwargs["input_ids"]
        calls.append(int(ids.shape[-1]))
    hook = target.model.register_forward_pre_hook(observe, with_kwargs=True)
    probe = model.head.project.weight
    out = []
    try:
        for update in range(1, (2 if case == "window" else 1) + 1):
            if stop[0]:
                raise InterruptedError("Allocation ended before a complete refresh measurement")
            optimizer.zero_grad(set_to_none=True)
            before = probe[0].detach().clone()
            calls.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result = distill_turn(model, teacher, row, seed=42, cursor=update-1, anchors=anchors,
                                  temperature=1., eos=eos, stop=stop,
                                  autocast_dtype=torch.bfloat16, max_new_tokens=32)
            if result is None:
                raise InterruptedError("Allocation ended during teacher-forced refresh")
            numerator, work, trace = result
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(work["supervised_prediction_rows"])
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            event = {"iteration": update, "work": dict(work), "anchor_cuts": [a["cut"] for a in trace],
                     "anchor_widths": [a["supervised_rows"] for a in trace],
                     "observed_teacher_input_lengths": list(calls), "grad_norm": float(norm),
                     "kl": numerator / work["supervised_prediction_rows"],
                     "adam_step": int(optimizer.state[probe]["step"]),
                     "changed_weight_values": int((probe[0] != before).sum()),
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "device_bytes": info.total_memory,
                     "seconds": seconds, "supervised_rows_per_second": work["supervised_prediction_rows"] / seconds}
            check_update(event, anchors, len(row["prompt_ids"]) + len(row["completion_ids"]), update)
            print(json.dumps({"event": "refresh_qualification_update", "case": case, **event}), flush=True)
            out.append(event)
    finally:
        hook.remove()
    return {"updates": out, "gpu": info.name, "uuid": identifier, "visible_devices": torch.cuda.device_count(),
            "job_id": os.environ["SLURM_JOB_ID"], "node": os.environ.get("SLURMD_NODENAME")}


def main():
    import torch
    from importlib.metadata import version

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["real", "window"], required=True)
    p.add_argument("--anchors", type=int, choices=CAPS, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--qualification-dir", type=Path, required=True)
    args = p.parse_args()
    stop = [False]
    def interrupt(signum, frame):
        stop[0] = True
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, interrupt)
    snap = json.loads(args.teacher_snapshot.read_text())
    if snap["model_id"] != "Qwen/Qwen3-8B" or Path(snap["path"]).name != snap["revision"]:
        raise ValueError("Expected a pinned Qwen3-8B teacher")
    original, sha = material(args.generation, snap["revision"], args.case)
    row = workload(original, args.case)
    identity = {"teacher_revision": snap["revision"], "case": args.case, "anchors": args.anchors,
                "input_kind": "regenerated_qwen_turn" if args.case == "real" else "synthetic_repeated_tokens",
                "source_turn": original["id"], "source_turn_sha256": sha,
                "generation_manifest_sha256": digest(args.generation / "manifest.json"),
                "python": str(Path(sys.executable).resolve()), "torch": str(torch.__version__),
                "transformers": version("transformers"), "cuda_runtime": torch.version.cuda,
                "seed": 42, "global_batch_turns": 1, "saved_activation_offload": False,
                "source_sha256": {name:digest(Path(__file__).with_name(name)) for name in (
                    "qualify_refresh_warmup.py", "refresh_warmup.py", "reserve_b.py", "reserve_teacher.py",
                    "regenerated_rows.py", "qualify_h100.py", "profile_training_window.py")}}
    dest = args.qualification_dir
    dest.mkdir(exist_ok=True, parents=True)
    length = len(row["prompt_ids"]) + len(row["completion_ids"])
    name = f"refresh-{args.case}-a{args.anchors}"
    passed = dest / (name + ".passed.json")
    with stage_lock(dest / (name + ".lock")):
        if passed.exists():
            record = json.loads(passed.read_text())
            check_receipt(record, identity, length)
            print(json.dumps(record), flush=True)
            return 0
        try:
            result = measure(snap, row, args.case, args.anchors, stop)
            inventory = args.teacher_snapshot.parent / "qualification" / result["job_id"] / "nvidia-smi.csv"
            if inventory.is_file():
                result["allocation_gpu_inventory"] = inventory.read_text().strip().splitlines()
            receipt = {"status": "passed", "identity": identity, **result}
            check_receipt(receipt, identity, length)
            write_json(passed, receipt)
            return 75 if stop[0] else 0
        except Exception as exc:
            failure = {"status": "interrupted" if stop[0] else "failed", "identity": identity,
                       "exception": type(exc).__name__, "error": str(exc), "job_id": os.environ.get("SLURM_JOB_ID")}
            write_json(dest / (name + ".last-failure.json"), failure)
            if stop[0]:
                return 75
            raise


if __name__ == "__main__":
    raise SystemExit(main())
