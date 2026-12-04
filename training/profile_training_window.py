"""Measure full-window training memory with explicitly synthetic, disposable inputs."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import UUID


def repeat_ids(ids, n):
    if not ids or n < 1:
        raise ValueError("Window profiling requires a nonempty token sequence and a positive length")
    repeats = (n + len(ids) - 1) // len(ids)
    return (ids * repeats)[:n]


def checked_architecture_window(receipt, identity):
    device=receipt["allocation"]
    if (receipt["status"]!="passed" or receipt["identity"]!=identity or device.get("visible_devices")!=1
            or "H100" not in device["name"] or not device["bf16"] or not UUID(device["uuid"]).int
            or not receipt.get("job_id")):
        raise ValueError("Architecture memory qualification requires one physical H100 and its original job")
    rows=receipt["iterations"]
    if [(r["scenario"],r["iteration"]) for r in rows]!=[("endpoint",1),("endpoint",2),("four_rounds",1),("four_rounds",2)]:
        raise ValueError("Missing architecture memory update")
    expected=[7]*4 if identity["mode"]=="always_refresh" else [identity["states"]]*3+[7]
    for i,row in enumerate(rows,1):
        branch=row["branch"]
        if (row["adam_step"]!=i or not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm"]) or row["grad_norm"]<=0
                or not math.isfinite(row["seconds"]) or row["seconds"]<=0 or row["device_total"]!=device["bytes"]
                or not 0<row["max_memory_allocated"]<=row["max_memory_reserved"]<=row["device_total"]
                or not 0<row["observed_context"]<=8192 or branch["loss_rows"]<=0):
            raise ValueError("Architecture memory qualification lacks finite optimizer or memory evidence")
        if row["scenario"]=="endpoint" and row["observed_context"]!=8192:
            raise ValueError("The endpoint did not reach the registered 8192 tokens")
        if row["scenario"]=="four_rounds" and (branch["widths"]!=[7]*4 or branch["queries"]!=expected):
            raise ValueError("The four-round control used the wrong query count or proposal width")


def main():
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM
    from .native_baselines import NativeObjective
    from .regenerated_rows import validate_turn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("eagle3","peagle","dspark","dflash","b"), required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--deepspec-root", required=True)
    p.add_argument("--material", type=Path, required=True)
    p.add_argument("--offload-activations", action="store_true")
    p.add_argument("--b-states",type=int,choices=(7,16),default=16)
    p.add_argument("--b-mode",choices=("recurrent","matched_fresh","stop_reserve_grad","always_refresh"),default="recurrent")
    p.add_argument("--receipt",type=Path)
    args = p.parse_args()
    from .qualification_probe import allocation
    from .candidate_retention import sha_file,write_json
    measured=[]
    identity=None
    if args.receipt:
        if args.method!="b":
            p.error("Architecture window receipts apply to Experiment 2")
        identity={"mode":args.b_mode,"states":args.b_states,"material_sha256":sha_file(args.material),
                  "teacher_sha256":sha_file(args.teacher_snapshot),"source_commit":Path.cwd().name,
                  "saved_tensor_offload":args.offload_activations}
        if args.receipt.exists():
            previous=json.loads(args.receipt.read_text())
            checked_architecture_window(previous,identity)
            return
        gpu=allocation()
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Training-window profiling requires an H100")
    sys.path.insert(0, args.deepspec_root)
    snap = json.loads(args.teacher_snapshot.read_text())
    if snap["model_id"] != "Qwen/Qwen3-8B" or Path(snap["path"]).name != snap["revision"]:
        raise ValueError("Expected a pinned local Qwen3-8B snapshot")
    with args.material.open() as f:
        row = validate_turn(json.loads(f.readline()), split="train", revision=snap["revision"])
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    teacher = AutoModelForCausalLM.from_pretrained(
        snap["path"], local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    # Record actual Qwen context, including previously cached tokens for B's verifier.
    max_context = [0]
    def context_hook(module, args, kwargs):
        ids = kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        past = int(cache.get_seq_length()) if cache is not None else 0
        max_context[0] = max(max_context[0], past + ids.shape[-1])
    hook = teacher.model.register_forward_pre_hook(context_hook, with_kwargs=True)
    if args.method == "b":
        from .reserve_b import ReserveB, ReserveConfig
        from .reserve_teacher import QwenBranchTeacher
        from .reserve_rollout import train_cycle

        model = ReserveB(ReserveConfig(states=args.b_states,mode=args.b_mode)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, betas=(.9,.95), weight_decay=.01, fused=True)
        branch = QwenBranchTeacher(teacher, model.c)
        scenarios = [("endpoint", 8185, 7), ("four_rounds", 8160, 32)]
        def compute(i, prefix_size, cap):
            prefix = repeat_ids(row["prompt_ids"], prefix_size)
            rng = torch.Generator(device=device).manual_seed(42+i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cycle = train_cycle(model, branch, prefix, generator=rng, eos=(), mode="greedy",
                                    phase="joint", max_new_tokens=cap)
            details = dict(queries=cycle.queries,widths=cycle.widths,reached=cycle.reached,
                           accepted=cycle.accepted, loss_rows=cycle.loss_rows, emitted=len(cycle.emitted))
            expected=[7]*4 if args.b_mode=="always_refresh" else [args.b_states]*3+[7]
            if cap == 32 and (cycle.queries != expected or cycle.widths != [7]*4):
                raise RuntimeError(f"The B joint memory profile did not exercise four full draft rounds: {details}")
            return cycle.loss, details
    else:
        from deepspec.utils import BF16Optimizer
        from deepspec.utils.metrics import reset as reset_metrics
        fd, name = tempfile.mkstemp()
        os.close(fd)
        os.unlink(name)
        dist.init_process_group("nccl", init_method=f"file://{name}", world_size=1, rank=0, device_id=device)
        model = NativeObjective(args.method, teacher, args.deepspec_root, snap["path"]).to(device, torch.bfloat16)
        optimizer = BF16Optimizer(model, lr=6e-4, total_steps=20, warmup_ratio=.04, weight_decay=0.)
        sample = {"prompt_ids":repeat_ids(row["prompt_ids"],4096),
                  "completion_ids":repeat_ids(row["completion_ids"],4096),
                  "assistant_loss_mask":[0]*4096 + [1]*4096}
        scenarios = [("native",4096,4096)]
        def compute(i, prefix_size, cap):
            batch = model.features(teacher, sample, device)
            loss = model(batch)
            reset_metrics()
            return loss, {}
    try:
        for scenario, prefix_size, cap in scenarios:
            for i in range(2):
                max_context[0] = 0
                if args.method == "b":
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                saved = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.offload_activations else nullcontext()
                with saved:
                    loss, details = compute(i, prefix_size, cap)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("The synthetic training-window loss is nonfinite")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                if norm.item() <= 0:
                    raise RuntimeError("No draft gradient was produced by the memory workload")
                optimizer.step()
                torch.cuda.synchronize()
                if scenario != "four_rounds" and max_context[0] != 8192:
                    raise RuntimeError(f"Observed target context {max_context[0]}, expected 8192")
                if max_context[0] > 8192:
                    raise RuntimeError("The target verification exceeded its 8192-token window")
                record=dict(event="window_profile", input_kind="synthetic_repeated_tokens",
                                      method=args.method, scenario=scenario, iteration=i+1, observed_context=max_context[0],
                                      branch=details,
                                      source_turn=row["id"], saved_tensor_offload=args.offload_activations,
                                      anchors=512 if args.method in ("dspark","dflash") else None,
                                      max_memory_allocated=torch.cuda.max_memory_allocated(),
                                      max_memory_reserved=torch.cuda.max_memory_reserved(),
                                      device_total=torch.cuda.get_device_properties(device).total_memory,
                                      seconds=time.monotonic()-start)
                if args.receipt:
                    record.update(grad_norm=float(norm),loss=float(loss.detach()),
                                  adam_step=int(optimizer.state[model.head.project.weight]["step"]))
                measured.append(record)
                print(json.dumps(record),flush=True)
                del loss
    finally:
        hook.remove()
        if dist.is_initialized():
            dist.destroy_process_group()
    if args.receipt:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        record=dict(status="passed",identity=identity,allocation=gpu,job_id=os.environ["SLURM_JOB_ID"],iterations=measured)
        checked_architecture_window(record,identity)
        write_json(args.receipt,record)


if __name__ == "__main__":
    main()
