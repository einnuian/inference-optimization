"""Resume one drafter on a pair of L40S GPUs using the common Qwen corpus."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

from ..acquire_released import write_record
from ..corpus_sources import sha_file
from ..native_export_contract import TARGET
from . import artifacts
from .l40s_inputs import LEDGER
from .l40s_tokens import PARSER
from .train import atomic_save


@dataclass(frozen=True)
class Recipe:
    limit: int
    epochs: int
    batch: int
    lr: float = 6e-4
    seed: int = 42
    warmup: float = .04


PLAN = {
    "compact": Recipe(3072, 6, 112, seed=43),
    "dspine": Recipe(3072, 6, 112),
    "dspark": Recipe(4096, 10, 512),
    "eagle3": Recipe(4096, 10, 512),
    "eagle4": Recipe(4096, 1, 1, lr=1e-4),
    "eagle4_head": Recipe(4096, 1, 1, lr=1e-3),
    "peagle": Recipe(8192, 5, 2),
}
STOP = None


def request_stop(sig, _frame):
    global STOP
    STOP = sig


def phases(method):
    return (method, "eagle4_head") if method == "eagle4" else (method,)


def epoch_order(length, epoch):
    # The two DSpine runs vary model initialization. Every method sees the same
    # permutation for a given corpus length and epoch.
    return torch.randperm(length, generator=torch.Generator().manual_seed(42 + epoch)).numpy()


class Corpus:
    def __init__(self, folder, cap):
        inv = artifacts.read(folder / "manifest.json")
        if inv["target"] != TARGET or inv["parser"] != PARSER or inv["source"]["reference"] != LEDGER:
            raise ValueError("The teacher, parser or training split changed")
        for name in ("tokens.bin", f"index-{cap}.npy", "counts.npy"):
            if sha_file(folder / name) != inv["files"][name]:
                raise ValueError(f"Training bytes changed in {name}")
        self.identity = artifacts.digest(inv)
        self.index = np.load(folder / f"index-{cap}.npy", allow_pickle=False)
        self.data = np.memmap(folder / "tokens.bin", dtype="<i4", mode="r")
        self.counts = np.load(folder / "counts.npy", allow_pickle=False)
        self.summary = inv["limits"][str(cap)]
        starts, lengths = self.index[:, 0], self.index[:, 1]
        if (len(self.index) != self.summary["conversations"] or lengths.min() < 14 or lengths.max() > cap
                or starts.min() < 0 or (starts + lengths).max() > len(self.data)):
            raise ValueError("Invalid training offsets")

    def row(self, index, device):
        offset, length = self.index[index, :2]
        signed = torch.from_numpy(self.data[offset:offset + length].astype(np.int64)).to(device)[None, :]
        supervised = signed < 0
        return torch.where(supervised, -1 - signed, signed), supervised.long()


def build(method, teacher, snapshot, root, device, counts):
    if method in {"compact", "dspine"}:
        from . import l40s_spine as module
    elif method.startswith("eagle4"):
        from . import l40s_eagle4 as module
    else:
        from . import l40s_native as module
    kwargs = dict(token_counts=counts) if method == "peagle" else {}
    return module.build(method, teacher, snapshot, root, device, **kwargs)


def restore(path, signature):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["signature"] != signature:
        raise ValueError("Checkpoint inputs or training configuration changed")
    return saved


def peak():
    return [round(torch.cuda.max_memory_allocated(i) / (2 ** 30), 3) for i in (0, 1)]


def offload(method, model, length):
    # Keep weights resident. Save long P-EAGLE activations on the host and
    # restore them to the original device as backward consumes them.
    if method != "peagle" or length <= 2048:
        return nullcontext()
    resident = {p.untyped_storage().data_ptr() for p in (*model.parameters(), *model.buffers())}

    def pack(t):
        if t.is_cuda and t.nbytes > 2**20 and t.untyped_storage().data_ptr() not in resident:
            return (t.device, t.detach().cpu())
        return t.detach()

    def unpack(item):
        return item[1].to(item[0]) if isinstance(item, tuple) else item

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def stage(method, run, root, snapshot, teacher, data, device):
    from deepspec.utils import BF16Optimizer, seed_all
    cfg = PLAN[method]
    n = len(data.index)
    batches = math.ceil(n / cfg.batch)
    total = cfg.epochs * batches
    folder = run / method
    folder.mkdir(exist_ok=True)
    previous = run / "eagle4" / "trained.pt" if method == "eagle4_head" else None
    signature = dict(method=method, recipe=asdict(cfg), corpus=data.identity, teacher=TARGET,
                     revision=os.environ["HPML_REVISION"], torch=str(torch.__version__),
                     steps=total, parent_sha256=sha_file(previous) if previous else None)
    ready, final, latest = folder / "complete.json", folder / "trained.pt", folder / "latest.pt"
    if ready.exists():
        receipt = artifacts.read(ready)
        if receipt["signature"] != signature or sha_file(final) != receipt["sha256"]:
            raise ValueError("Invalid prior stage")
        return 0
    seed_all(cfg.seed)
    model = build(method, teacher, snapshot, root, device, data.counts)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.device != device for p in params) or any(t.requires_grad for t in teacher.parameters()):
        raise ValueError("Check draft and teacher placement")
    start_step = 0
    saved = restore(latest, signature) if latest.exists() else None
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        start_step = saved["step"]
    elif previous:
        model.load_stage1(torch.load(previous, map_location="cpu", mmap=True, weights_only=True))
    model.train()
    opt = BF16Optimizer(model, lr=cfg.lr, total_steps=total, warmup_ratio=cfg.warmup, weight_decay=0.)
    # AdamW's foreach path creates a full additional copy of the parameter list.
    for group in opt.optimizer.param_groups:
        group["foreach"] = False
    if saved:
        opt.load_state_dict(saved["optimizer"])
        del saved
    print(json.dumps(dict(event="ready", data=data.summary, start_step=start_step,
                          trainable=sum(p.numel() for p in params), **signature)))
    write_record(folder / "run.json", signature)

    def save(completed):
        atomic_save(latest, dict(signature=signature, step=completed, model=model.state_dict(),
                                 optimizer=opt.state_dict()))
        print(json.dumps(dict(event="checkpoint", method=method, step=completed)))

    def backward(idx, progress, divisor):
        ids, mask = data.row(idx, torch.device("cuda:0"))
        with offload(method, model, ids.size(1)):
            value = model(teacher, ids, mask, progress).float().reshape(())
        (value / divisor).backward()
        return value.detach()

    if start_step == 0 and not STOP:
        # Check a real long context before committing the first update.
        longest = int(data.index[:, 1].argmax())
        loss = backward(longest, 0., 1)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or norm.item() <= 0:
            raise ArithmeticError("Invalid first gradient")
        model.zero_grad(set_to_none=True)
        print(json.dumps(dict(event="context_check", length=int(data.index[longest, 1]),
                              loss=loss.item(), peak_gib=peak())))
    first = saved_at = time.monotonic()
    order = None
    last_save = done = start_step
    elapsed = 0.
    for step in range(start_step, total):
        if STOP:
            break
        epoch, batch = divmod(step, batches)
        if order is None or batch == 0:
            order = epoch_order(n, epoch)
        indices = order[batch * cfg.batch:(batch + 1) * cfg.batch]
        seed_all(cfg.seed + step)
        tick = time.monotonic()
        avg = torch.zeros((), device=device)
        for idx in indices:
            avg += backward(idx, step / total, len(indices)) / len(indices)
            if STOP:
                break
        if STOP:
            model.zero_grad(set_to_none=True)
            break
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not torch.isfinite(avg) or (step == 0 and norm.item() <= 0):
            raise ArithmeticError("Invalid training loss or gradient")
        lr = opt.get_learning_rate()
        opt.step()
        torch.cuda.synchronize(device)
        elapsed += time.monotonic() - tick
        done = step + 1
        if done - start_step <= 5 or done % 50 == 0 or done % batches == 0:
            event = dict(method=method, job=os.environ["SLURM_JOB_ID"], step=done, steps=total,
                         lr=lr, loss=avg.item(), grad_norm=norm.item(), peak_gib=peak(),
                         active_seconds=elapsed, allocation_steps=done-start_step,
                         remaining_active_hours=elapsed * (total-done) / (done-start_step) / 3600,
                         session_seconds=time.monotonic()-first)
            print(json.dumps(event))
            with (folder / "progress.jsonl").open("a") as log:
                print(json.dumps(event), file=log)
        if done == 1 or time.monotonic() - saved_at >= 1800 or done % batches == 0:
            save(done)
            last_save, saved_at = done, time.monotonic()
    if done < total:
        if last_save != done:
            save(done)
        if STOP == signal.SIGUSR1 and done > start_step:
            return 75
        raise InterruptedError("Training stopped before another full update or during preemption")
    atomic_save(final, model.state_dict())
    write_record(ready, dict(signature=signature, sha256=sha_file(final)))
    return 0


def train(root, base, method):
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda:1")
    if torch.cuda.device_count() != 2 or any("L40S" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Training requires two L40S GPUs on one node")
    torch.cuda.set_device(device)
    artifacts.source(root)
    snapshot = artifacts.snapshot(root)
    data = Corpus(base / "inputs", PLAN[method].limit)
    teacher = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda:0").eval().requires_grad_(False)
    run = base / "runs" / method
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        dist.init_process_group("nccl", init_method=f"file://{tmp}/init", rank=0, world_size=1, device_id=device)
        try:
            for phase in phases(method):
                status = stage(phase, run, root, snapshot, teacher, data, device)
                if status:
                    return status
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            dist.destroy_process_group()
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=sorted(set(PLAN) - {"eagle4_head"}))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    args = p.parse_args()
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    status = train(args.root, args.base, args.method)
    if status == 75:
        # Only a Slurm wall-time warning after positive checkpointed progress
        # requests another allocation. Exceptions never trigger a retry.
        subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)
    else:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
