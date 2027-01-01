"""FP32 optimization and verified restarts for the screened H100 run."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile

import torch

from ..candidate_retention import sha_file, sync_dir, write_json
from .artifacts import digest, read
from .h100_corpus import ROWS, WIDTH, ANCHORS
from .h100_storage import require_space

BATCH, EPOCHS, SEED = 512, 10, 42
PER_EPOCH = ROWS // BATCH
STEPS = PER_EPOCH * EPOCHS
WARMUP = int(.04 * STEPS)
PEAK = 6e-4
FIELDS = ("tokens", "anchors", "labels")
SAVES = (64, 256, WARMUP, *(PER_EPOCH * e for e in range(1, EPOCHS + 1)))
MARGIN = 1024**3


def learning_rate(step):
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Invalid optimizer step")
    if step <= WARMUP:
        return PEAK * step / WARMUP
    return PEAK * .5 * (1 + math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP)))


class Update:
    """Accumulate 512 conversation gradients on the FP32 masters."""
    def __init__(self, model):
        self.weights = {k: w for k, w in model.named_parameters() if w.requires_grad}
        self.master = {k: w.detach().to(torch.float32, copy=True).requires_grad_()
                       for k, w in self.weights.items()}
        self.codes = getattr(model, "transfer_codes", None)
        self.opt = torch.optim.AdamW(list(self.master.values()), lr=learning_rate(1),
                                     betas=(.9, .999), eps=1e-8, weight_decay=0.,
                                     fused=next(iter(self.master.values())).is_cuda)
        self.size = sum(p.numel() for p in self.master.values())
        codes = self.codes.nbytes if self.codes is not None else 0
        self.restart_bytes = self.size * 12 + codes + 32 * 1024**2
        self.candidate_bytes = sum(p.nbytes for p in self.weights.values()) + codes + 8 * 1024**2
        self.collected = 0

    def collect(self):
        for k, weight in self.weights.items():
            if weight.grad is None:
                raise RuntimeError(f"Missing gradient for {k}")
            master = self.master[k]
            if master.grad is None:
                master.grad = weight.grad.detach().to(torch.float32, copy=True)
            else:
                master.grad.add_(weight.grad)
            weight.grad = None
        self.collected += 1

    @torch.no_grad()
    def step(self, step):
        if self.collected != BATCH:
            raise RuntimeError("Incomplete accumulation")
        norm = torch.nn.utils.clip_grad_norm_(list(self.master.values()), 1., error_if_nonfinite=True)
        if norm.item() <= 0:
            raise ArithmeticError("Zero global gradient")
        lr = learning_rate(step)
        self.opt.param_groups[0]["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.collected = 0
        for k, p in self.weights.items():
            p.copy_(self.master[k])
        return lr, norm.item()


def initial():
    return dict(step=0, batches=[], counts=dict.fromkeys(FIELDS, 0),
                training_seconds=0., validations={})


def advance(p, rows, reference, seconds):
    step, key = p["step"] + 1, digest(rows)
    if len(rows) != BATCH or step > STEPS or not math.isfinite(seconds) or seconds < 0.:
        raise ValueError("Invalid training update")
    if reference is not None and (step > len(reference) or reference[step-1] != key):
        raise ValueError(f"Different training windows at step {step}")
    for name in FIELDS:
        p["counts"][name] += sum(row[name] for row in rows)
    p["batches"].append(key)
    p["step"] = step
    p["training_seconds"] += seconds
    return key


def validate_progress(p, reference=None):
    step, counts = p["step"], p["counts"]
    if (type(step) is not int or not 0 <= step <= STEPS or len(p["batches"]) != step
            or not all(re.fullmatch("[a-f0-9]{64}", item) for item in p["batches"])
            or (reference is not None and p["batches"] != reference[:step])
            or set(counts) != set(FIELDS) or any(type(n) is not int for n in counts.values())
            or not step * BATCH <= counts["anchors"] <= step * BATCH * ANCHORS
            or not counts["anchors"] <= counts["labels"] <= counts["anchors"] * WIDTH
            or not counts["anchors"] <= counts["tokens"] <= step * BATCH * 4096
            or not math.isfinite(p["training_seconds"]) or p["training_seconds"] < 0.
            or any(int(s) > step or int(s) < 0 for s in p["validations"])):
        raise ValueError("Invalid step, exposure or progress in checkpoint")


def state(signature, progress, update):
    if update.collected:
        raise RuntimeError("Save at an optimizer boundary")
    return dict(signature=signature, progress=progress, optimizer=update.opt.state_dict(),
                master={k: p.detach() for k, p in update.master.items()}, codes=update.codes)


def _same(value, expected):
    if (not isinstance(value, torch.Tensor) or value.shape != expected.shape
            or value.dtype != expected.dtype):
        raise ValueError("Wrong tensor layout in checkpoint")
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite tensor in checkpoint")


def verify(saved, signature, update, reference=None):
    if saved["signature"] != signature or list(saved["master"]) != list(update.master):
        raise ValueError("Unexpected checkpoint identity")
    p, opt = saved["progress"], saved["optimizer"]
    validate_progress(p, reference)
    if update.codes is None:
        if saved["codes"] is not None:
            raise ValueError("Unexpected transfer codes")
    else:
        _same(saved["codes"], update.codes)
    for name, param in update.master.items():
        _same(saved["master"][name], param)
    group, = opt["param_groups"]
    expected, = update.opt.state_dict()["param_groups"]
    if group != {**expected, "lr": learning_rate(max(p["step"], 1))}:
        raise ValueError("Wrong optimizer settings")
    if set(opt["state"]) != (set(group["params"]) if p["step"] else set()):
        raise ValueError("Incomplete optimizer")
    if p["step"]:
        for idx, param in zip(group["params"], update.master.values(), strict=True):
            fields = opt["state"][idx]
            if set(fields) != {"step", "exp_avg", "exp_avg_sq"} or fields["step"].item() != p["step"]:
                raise ValueError("Wrong optimizer step or moments")
            _same(fields["exp_avg"], param)
            _same(fields["exp_avg_sq"], param)
            if torch.any(fields["exp_avg_sq"] < 0):
                raise ValueError("Invalid Adam second moment")
    return p


@torch.no_grad()
def restore(saved, signature, update, reference=None):
    if update.collected:
        raise RuntimeError("Discard pending gradients before restore")
    p = verify(saved, signature, update, reference)
    for k, param in update.master.items():
        param.copy_(saved["master"][k])
        update.weights[k].copy_(param)
    if update.codes is not None:
        update.codes.copy_(saved["codes"])
    update.opt.load_state_dict(saved["optimizer"])
    return p


def load_verified(folder, receipt):
    path = folder / receipt["name"]
    if (path.parent != folder or path.is_symlink() or path.stat().st_size != receipt["bytes"]
            or sha_file(path) != receipt["sha256"]):
        raise ValueError(f"Damaged checkpoint {path}")
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def _write(path, payload, allowance, check):
    require_space(path.parent, allowance + MARGIN, 4)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            torch.save(payload, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            info = dict(name=path.name, bytes=tmp.tell(), sha256=sha_file(staged))
            if info["bytes"] > allowance:
                raise OSError("Checkpoint exceeded its storage allowance")
            check(torch.load(staged, weights_only=True, mmap=True, map_location="cpu"))
            os.replace(staged, path)
            sync_dir(path.parent)
            return info
        finally:
            staged.unlink(missing_ok=True)


def resume(folder, signature, update, reference=None):
    latest = read(folder / "latest.json")
    if latest["name"] not in ("resume-a.pt", "resume-b.pt"):
        raise ValueError("Invalid restart path")
    saved = load_verified(folder, latest)
    p = restore(saved, signature, update, reference)
    if latest["step"] != p["step"] or latest["progress_sha256"] != digest(p):
        raise ValueError("Restart receipt differs from saved progress")
    return p


def save(folder, signature, p, update):
    """Rotate two restarts. A crash before publishing latest.json preserves its target."""
    current = folder / "latest.json"
    previous = read(current) if current.exists() else None
    if previous and (previous["step"] > p["step"] or previous["name"] not in ("resume-a.pt", "resume-b.pt")):
        raise ValueError("Unexpected restart sequence")
    slot = "b" if previous and previous["name"] == "resume-a.pt" else "a"
    path = folder / f"resume-{slot}.pt"
    info = _write(path, state(signature, p, update), update.restart_bytes,
                  lambda saved: verify(saved, signature, update))
    info.update(step=p["step"], progress_sha256=digest(p))
    write_json(current, info)
    return info


def freeze(folder, signature, p, update):
    """Keep only BF16 draft parameters and necessary frozen codes at fixed milestones."""
    step = p["step"]
    name = f"fixed-{step:05d}.pt"
    header = dict(signature=signature, step=step, exposure=digest(p["batches"]),
                  metrics=p["validations"][str(step)])
    receipt = folder / f"fixed-{step:05d}.json"

    def identical(value, expected):
        _same(value, expected)
        return torch.equal(value.reshape(-1).view(torch.uint8),
                           expected.detach().cpu().reshape(-1).view(torch.uint8))

    def check(saved):
        if saved["header"] != header or list(saved["model"]) != list(update.weights):
            raise ValueError("Changed evaluation snapshot")
        for k, param in update.weights.items():
            if not identical(saved["model"][k], param):
                raise ValueError("Published weights differ from the current parameters")
        if update.codes is None:
            if saved["codes"] is not None:
                raise ValueError("Unexpected transfer codes")
        elif not identical(saved["codes"], update.codes):
            raise ValueError("Published transfer codes differ")

    if receipt.exists():
        info = read(receipt)
        if info["name"] != name:
            raise ValueError("Wrong evaluation path")
        check(load_verified(folder, info))
        return info
    payload = dict(header=header, model={k: p.detach() for k, p in update.weights.items()},
                   codes=update.codes)
    info = _write(folder / name, payload, update.candidate_bytes, check)
    write_json(receipt, info)
    return info
