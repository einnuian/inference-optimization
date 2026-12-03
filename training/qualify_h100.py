"""Run one qualification gate per invocation and retain auditable GPU evidence."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from .regenerated_rows import validate_turn


METHODS = ("eagle3", "peagle", "dflash", "dspark", "b")
STAGES = ("kernels", "generate", "select-rows", "step", "restart", "native-anchors", "window")


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def pick_rows(generation, revision, output, max_length):
    manifest = json.loads((generation / "manifest.json").read_text())
    source = generation / "turns.jsonl"
    identity = manifest["identity"]
    if identity.get("revision") != revision or identity.get("split") != "train":
        raise ValueError("The generation export must contain pinned train turns")
    if digest(source) != manifest["files"]["turns.jsonl"]:
        raise ValueError("Generated turn hash differs from the immutable generation manifest")
    chosen = []
    with source.open("rb") as f:
        for line in f:
            row = validate_turn(json.loads(line), split="train", revision=revision)
            if (len(row["completion_ids"]) >= 16 and len(row["prompt_ids"])+len(row["completion_ids"]) <= max_length
                    and row["conversation_id"] not in {r["conversation_id"] for _, r in chosen}):
                chosen.append((line, row))
                if len(chosen) == 2:
                    break
    if len(chosen) != 2:
        raise ValueError("The generation slice contains fewer than two eligible distinct conversations")
    data = b"".join(line for line, _ in chosen)
    if output.exists() and output.read_bytes() != data:
        raise ValueError("Qualification turn selection changed; use a new qualification directory")
    if not output.exists():
        with tempfile.NamedTemporaryFile("wb", dir=output.parent, delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, output)
    return dict(real_turns=[{"id":r["id"], "prompt_tokens":len(r["prompt_ids"]),
                             "completion_tokens":len(r["completion_ids"])} for _,r in chosen],
                material_sha256=digest(output), generation_manifest_sha256=digest(generation / "manifest.json"))


def log_events(path):
    with path.open(errors="replace") as f:
        for line in f:
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                yield value


def check_step(events, method, step):
    ready = [r for r in events if r.get("event") == "ready"]
    observed = [r for r in events if r.get("step") == step and "grad_norm" in r]
    if len(ready) != 1 or len(observed) != 1:
        raise ValueError("The trainer did not report the requested single optimizer step")
    if ready[0].get("completed" if method=="b" else "restored_steps") != step-1:
        raise ValueError("The restored step differs from the expected checkpoint boundary")
    result = observed[0]
    if not math.isfinite(result["grad_norm"]) or result["grad_norm"] <= 0:
        raise ValueError("The registered draft reported a zero or nonfinite gradient")
    value = result["kl"] if method == "b" else result["native_loss"]
    if not math.isfinite(value):
        raise ValueError("The native training loss is nonfinite")
    return dict(start_step=step-1, end_step=step, ready=ready[0], optimizer_step=result)


def check_state(checkpoint, method):
    """Read the durable optimizer counter and sample its weights through the mapped file."""
    import torch
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    step = state["completed_steps" if method == "b" else "steps"]
    moments = state["optimizer"]
    if method == "b":
        params = state["model"].values()
    else:
        params = moments["fp32_params"]
        moments = moments["optimizer_state_dict"]
    latest = max((float(s["step"]) for s in moments["state"].values()), default=0.)
    if latest != step:
        raise ValueError(f"Checkpoint counter {step} differs from Adam state {latest}")
    identity = checkpoint.parent/("run-signature.json" if method == "b" else "run.json")
    if json.loads(json.dumps(state["signature"])) != json.loads(identity.read_text()):
        raise ValueError("Checkpoint signature differs from its run identity")
    fingerprint = hashlib.sha256()
    for tensor in params:
        if not tensor.is_floating_point() or not tensor.numel():
            continue
        flat = tensor.reshape(-1)
        ids = torch.linspace(0, flat.numel()-1, steps=min(flat.numel(),16), dtype=torch.float64).long()
        fingerprint.update(flat[ids].float().contiguous().numpy().tobytes())
    return dict(checkpoint_step=step, maximum_adam_step=latest, checkpoint_bytes=checkpoint.stat().st_size,
                sampled_weight_sha256=fingerprint.hexdigest())


def trainer_args(args, step, full, material, run_dir):
    root = args.root
    shared = ["--teacher-snapshot", str(root/"teacher-snapshot.json"), "--run-dir", str(run_dir),
              "--save-every","1", "--stop-after-steps",str(step)]
    if args.method == "b":
        command = ["-m","training.train_reserve","--purpose","qualification","--rows",str(material),
                   "--warmup-steps","1","--joint-steps","1","--accumulation","1",*shared]
        if step > 1 or (run_dir/"run-signature.json").exists():
            command.append("--resume")
    else:
        command = ["-m","training.train_native","--purpose","smoke","--method",args.method,
                   "--deepspec-root",str(root/"sources/deepspec"),"--train",str(material),
                   "--global-batch","1","--epochs","1",*shared]
        if args.method in ("dflash","dspark") and not full:
            command += ["--smoke-anchors","4"]
    return command


def lease_fds():
    raw = os.environ.get("HPML_WORK_LEASE_FD")
    if raw is None:
        return ()
    fd = int(raw)
    if fd < 3:
        raise ValueError("Invalid worker lease descriptor")
    os.fstat(fd)
    return (fd,)


def inspect_checkpoint(python, path, method):
    cmd = ["-c", "import json,sys; from pathlib import Path; from training.qualify_h100 import check_state; print(json.dumps(check_state(Path(sys.argv[1]),sys.argv[2])))",
           str(path),method]
    return json.loads(subprocess.check_output([str(python),*cmd], text=True, pass_fds=lease_fds()))


def gpu_properties(python):
    cmd = ["-c", "import json,torch; p=torch.cuda.get_device_properties(0); print(json.dumps(dict(name=p.name,uuid=str(getattr(p,'uuid','')),bytes=p.total_memory,torch=torch.__version__,cuda=torch.version.cuda,bf16=torch.cuda.is_bf16_supported())))"]
    gpu = json.loads(subprocess.check_output([str(python),*cmd], text=True, pass_fds=lease_fds()))
    if "H100" not in gpu["name"] or not gpu["bf16"]:
        raise ValueError(f"Expected a BF16-capable H100, found {gpu}")
    return gpu


def recovered_step(folder, name, method, step):
    for old_log in sorted(folder.glob(name + "-[0-9]*.log"), reverse=True):
        try:
            return check_step(list(log_events(old_log)),method,step),old_log
        except ValueError:
            continue
    raise ValueError("The optimizer checkpoint advanced but its original step log is unavailable")


def launch(python, argv, log):
    print(json.dumps({"event":"start_qualification","argv":[str(python),*argv]}), flush=True)
    with log.open("wb") as f:
        proc = subprocess.run([str(python),*argv], stdout=f, stderr=subprocess.STDOUT, pass_fds=lease_fds())
    if proc.returncode:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-5000))
            print(f.read().decode(errors="replace"), file=sys.stderr)
        if proc.returncode == 75:
            raise InterruptedError("The child checkpointed after an allocation signal")
        raise RuntimeError(f"Qualification child exited {proc.returncode}; see {log}")
    return list(log_events(log))


@contextmanager
def stage_lock(path):
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--root", type=Path, default=os.environ.get("HPML_TRAIN_ROOT"))
    p.add_argument("--qualification-dir", required=True, type=Path)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--vllm-python", type=Path)
    p.add_argument("--b-python", type=Path)
    p.add_argument("--source-manifest", type=Path)
    p.add_argument("--source-input", type=Path)
    p.add_argument("--source-count", type=int, default=8)
    p.add_argument("--generation", type=Path)
    p.add_argument("--max-smoke-length", type=int, default=1024)
    p.add_argument("--offload-activations", action="store_true")
    args = p.parse_args()
    if args.root is None:
        p.error("--root or HPML_TRAIN_ROOT is required")
    if args.stage in ("step","restart","native-anchors","window") and args.method is None:
        p.error("This stage needs a method")
    if args.stage == "native-anchors" and args.method not in ("dflash","dspark"):
        p.error("Only DFlash and DSpark have the 512-anchor DeepSpec configuration")
    if args.offload_activations and args.stage != "window":
        p.error("Activation offload is a separate window-qualification variant")
    if args.stage == "generate" and not (args.source_input and args.source_manifest and args.vllm_python):
        p.error("Generation requires --source-input, --source-manifest and --vllm-python")
    if args.source_count <= 0 or args.max_smoke_length <= 0:
        p.error("Qualification limits must be positive")
    root = args.root = args.root.resolve()
    folder = args.qualification_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    material = folder/"real-turns.jsonl"
    generation = args.generation or folder/"generation"
    name = "-".join(x for x in [args.stage,args.method,"offload" if args.offload_activations else None] if x)
    passed = folder / (name + ".passed.json")
    source_files = [Path(__file__), Path(__file__).with_name("regenerated_rows.py")]
    module_dir = Path(__file__).parent
    if args.method:
        if args.method == "b":
            sources = ["reserve_b.py","reserve_rollout.py","reserve_teacher.py","train_reserve.py"]
        else:
            sources = ["native_baselines.py","train_native.py","peagle_qwen3_8b_config.json"]
        if args.stage == "window":
            sources.append("profile_training_window.py")
        source_files += [module_dir/source for source in sources]
    if args.stage == "kernels":
        source_files.append(module_dir/"check_h100_kernels.py")
    if args.stage == "generate":
        source_files += [module_dir/source for source in ("regenerate_turns.py","corpus_sources.py")]
    source_hashes = {src.name:digest(src) for src in source_files}
    snap = json.loads((root/"teacher-snapshot.json").read_text())
    job = os.environ.get("SLURM_JOB_ID")
    identity = dict(stage=args.stage, method=args.method, teacher_revision=snap["revision"], source_hashes=source_hashes,
                    saved_tensor_offload=args.offload_activations)
    if args.stage == "generate":
        identity.update(input_sha256=digest(args.source_input), manifest_sha256=digest(args.source_manifest),
                        conversation_limit=args.source_count)
    if args.stage == "select-rows":
        identity.update(generation_manifest_sha256=digest(generation/"manifest.json"), max_length=args.max_smoke_length)
    if args.method:
        identity["material_sha256"] = digest(material)
    native_py = root/"envs/baselines-torch291-cu126/bin/python"
    b_py = args.b_python or root.parent/"envs/team-peagle-cu124-py310/bin/python"
    worker_py = b_py if args.method == "b" else native_py
    launch_stage = args.stage
    if args.stage == "generate":
        worker_py = args.vllm_python
    if args.stage != "select-rows":
        identity["python"] = str(worker_py.resolve())
    lock_name = "updates-"+str(args.method) if args.stage in ("step","restart") else name
    with stage_lock(folder/(lock_name+".lock")):
        if passed.exists():
            previous = json.loads(passed.read_text())
            if previous["identity"] != identity:
                raise ValueError("Previous qualification evidence belongs to a different input or implementation")
            print(json.dumps(previous), flush=True)
            return 0
        intent = folder/(name+".intent.json")
        if intent.exists() and json.loads(intent.read_text()) != identity:
            raise ValueError("The interrupted work unit has different input or source hashes")
        write_json(intent,identity)
        started = time.time()
        log = folder/(name+f"-{time.time_ns()}.log")
        # The allocation worker signals the entire process group. Leave the trainer responsible
        # for its durable checkpoint and preserve control long enough to record its exit.
        stopping = [False]
        def stop(sig, frame):
            stopping[0] = True
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, stop)
        try:
            gpu = gpu_properties(worker_py) if launch_stage != "select-rows" else None
            if stopping[0]:
                raise InterruptedError("Allocation signal before work started")
            if launch_stage == "select-rows":
                result = pick_rows(generation,snap["revision"],material,args.max_smoke_length)
            elif launch_stage == "kernels":
                events = launch(native_py,["-m","training.check_h100_kernels",str(root/"sources/deepspec")],log)
                result = next(r for r in events if r.get("event") == "kernel_check")
            elif launch_stage == "generate":
                cmd = ["-m","training.regenerate_turns","--snapshot",str(root/"teacher-snapshot.json"),
                       "--input",str(args.source_input),"--manifest",str(args.source_manifest),
                       "--output",str(generation),"--state",str(folder/"generation.sqlite"),
                       "--stage","pilot","--split","train","--stop-index",str(args.source_count),"--batch-size","1"]
                launch(args.vllm_python,cmd,log)
                manifest = json.loads((generation/"manifest.json").read_text())
                if not manifest["counts"]["generated"] or manifest["identity"]["revision"] != snap["revision"]:
                    raise ValueError("The pinned vLLM generator did not produce target turns")
                for file, sha in manifest["files"].items():
                    if digest(generation/file) != sha:
                        raise ValueError(f"Generated file integrity failure: {file}")
                result = manifest
            elif launch_stage == "window":
                cmd = ["-m","training.profile_training_window","--method",args.method,
                       "--teacher-snapshot",str(root/"teacher-snapshot.json"),"--deepspec-root",str(root/"sources/deepspec"),
                       "--material",str(material)]
                if args.offload_activations:
                    cmd.append("--offload-activations")
                events = launch(worker_py,cmd,log)
                measurements = [r for r in events if r.get("event")=="window_profile"]
                expected = ["endpoint","four_rounds"] if args.method == "b" else ["native"]
                if len(measurements) != 2*len(expected):
                    raise ValueError("Full-window profiling did not finish its required cases")
                for scenario in expected:
                    observed = [r for r in measurements if r["scenario"] == scenario]
                    if [r["iteration"] for r in observed] != [1,2]:
                        raise ValueError(f"Missing optimizer iteration for {scenario}")
                    if scenario != "four_rounds" and any(r["observed_context"]!=8192 for r in observed):
                        raise ValueError("The required 8192-token forward did not occur")
                result = dict(input_kind="synthetic_repeated_tokens", iterations=measurements)
            else:
                full = launch_stage == "native-anchors"
                step = 2 if launch_stage == "restart" else 1
                prior = folder/f"step-{args.method}.passed.json"
                if step == 2 and not prior.exists():
                    raise ValueError("Restart qualification requires a passing first-step receipt")
                run_dir = folder/(f"short-{args.method}" + ("-native512" if full else ""))
                checkpoint = run_dir/("checkpoint.pt" if args.method=="b" else "latest.pt")
                prior_result = json.loads(prior.read_text()) if step==2 else None
                if prior_result is not None and prior_result["identity"]["material_sha256"] != digest(material):
                    raise ValueError("The initial optimizer checkpoint used different turns")
                before = inspect_checkpoint(worker_py,checkpoint,args.method) if checkpoint.exists() else None
                boundary = before["checkpoint_step"] if before else 0
                if boundary == step:
                    result, log = recovered_step(folder,name,args.method,step)
                    result["recovered_durable_step"] = True
                    state = before
                elif boundary == step-1:
                    if prior_result is not None and (not before or before != prior_result["result"]["state"]):
                        raise ValueError("Resume input differs from the verified first-step checkpoint")
                    events = launch(worker_py,trainer_args(args,step,full,material,run_dir),log)
                    result = check_step(events,args.method,step)
                    state = inspect_checkpoint(worker_py,checkpoint,args.method)
                else:
                    raise ValueError(f"Unexpected checkpoint boundary {boundary} for step {step}")
                if state["checkpoint_step"] != step:
                    raise ValueError("The optimizer step was reported before a durable checkpoint was committed")
                if prior_result and state["sampled_weight_sha256"] == prior_result["result"]["state"]["sampled_weight_sha256"]:
                    raise ValueError("The sampled learned weights did not change across the resumed step")
                result.update(state=state,input_kind="regenerated_qwen_turns",
                              anchors=(512 if full else 4) if args.method in ("dflash","dspark") else None)
            receipt = dict(status="passed",identity=identity,result=result,job_id=job,node=os.getenv("SLURMD_NODENAME"),gpu=gpu,seconds=time.time()-started,
                           log=str(log) if log.exists() else None)
            write_json(passed,receipt)
            print(json.dumps(receipt), flush=True)
            return 75 if stopping[0] else 0
        except Exception as exc:
            interrupted = stopping[0] or isinstance(exc,InterruptedError)
            failure = dict(status="interrupted" if interrupted else "failed",
                           identity=identity,job_id=job,error=str(exc),log=str(log),seconds=time.time()-started)
            write_json(folder/(name+".last-failure.json"),failure)
            if interrupted:
                return 75
            raise


if __name__ == "__main__":
    raise SystemExit(main())
