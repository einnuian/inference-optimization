"""Run a bounded local DSpine experiment on one 48 GiB-class development card."""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import time

import torch

from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import device_info, digest, snapshot, target_model
from .l40s_spine import DSpine, Preset
from .matched_round1 import STEPS, verify
from .overlap import sample_positions
from .train import atomic_save, check_data, learning_rate

ORDER = "4fb6b47cf9cf239441d9f8239e93ba3e0e59efe55881dfdb2aab00561e725d73"
CFG = Preset(slots=8, anchors=64)
BATCH, SEED, LIMIT = 8, 42, 64


def example(row, cursor, device, cfg=CFG, *, rule="assistant"):
    """Record the exact starts and unpadded labels for later cross-model checks."""
    prompt, answer = row["prompt_ids"], row["completion_ids"]
    cuts = sample_positions(len(answer), cfg.anchors, SEED, cursor, rule)
    starts = torch.tensor(cuts, device=device) + len(prompt) - 1
    labels = [answer[i:i + cfg.slots - 1] for i in cuts]
    ids = torch.tensor([prompt + answer], device=device)
    mask = torch.tensor([row["assistant_loss_mask"]], device=device)
    receipt = dict(tokens=ids.numel(), anchors=len(cuts), labels=sum(map(len, labels)),
                   sha256=digest([cursor, row["id"], cuts, labels]))
    if rule == "matched":
        receipt["second"] = sum(len(block) >= 2 for block in labels)
    return ids, mask, starts, receipt


class Update:
    """Keep FP32 parameters, accumulated gradients and Adam moments across BF16 passes."""
    def __init__(self, model):
        self.weights = dict(model.named_parameters())
        self.master = {k: p.detach().to(torch.float32, copy=True).requires_grad_()
                       for k, p in self.weights.items()}
        self.opt = torch.optim.AdamW(list(self.master.values()), lr=learning_rate(1, STEPS),
                                     betas=(.9, .95), weight_decay=.01, fused=True)

    def collect(self):
        for k, p in self.weights.items():
            if p.grad is None:
                raise RuntimeError(f"Missing gradient for {k}")
            m = self.master[k]
            if m.grad is None:
                m.grad = p.grad.detach().float()
            else:
                m.grad.add_(p.grad)
            p.grad = None

    @torch.no_grad()
    def step(self, step):
        norm = torch.nn.utils.clip_grad_norm_(list(self.master.values()), 1., error_if_nonfinite=True)
        if norm.item() <= 0:
            raise ArithmeticError("Zero global gradient")
        lr = learning_rate(step, STEPS)
        self.opt.param_groups[0]["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        for k, p in self.weights.items():
            p.copy_(self.master[k])
        return lr, norm.item()


def backward(model, teacher, row, cursor, step, divisor, *, rule="assistant"):
    ids, mask, starts, receipt = example(row, cursor, model.head.device, model.cfg, rule=rule)
    loss = model(teacher, ids, mask, (step - 1) / STEPS, starts=starts,
                 allow_boundary=rule == "matched") / receipt["labels"]
    (loss / divisor).backward()
    return loss.detach(), receipt


def pilot(train, valid, order, teacher, model, emit):
    from .spine_pilot_eval import evaluate
    update = Update(model)
    total = 0.
    history = []
    for step in range(1, LIMIT + 1):
        if step in (1, 9, 33):
            emit(event="validation", step=step-1, **evaluate(model, teacher, valid))
        model.train()
        torch.manual_seed(SEED + step)
        torch.cuda.synchronize()
        start = time.monotonic()
        work = []
        avg = 0.
        for cursor in range((step - 1)*BATCH, step*BATCH):
            loss, receipt = backward(model, teacher, train[order[cursor]], cursor, step, BATCH)
            update.collect()
            work.append(receipt)
            avg = avg + loss / BATCH
        if not math.isfinite(avg.item()):
            raise ArithmeticError("Nonfinite training objective")
        lr, norm = update.step(step)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        total += elapsed
        history.append(digest(work))
        emit(event="update", step=step, lr=lr, norm=norm, mean_loss=avg.item(),
             seconds=elapsed, training_seconds=total, exposure_sha256=history[-1],
             **{k: sum(w[k] for w in work) for k in ("anchors", "labels", "tokens")})
        if step == 1:
            # Exercise a long context with Adam state allocated and gradients resident.
            with train.path.open("rb") as source:
                longest = max(enumerate(map(json.loads, source)),
                              key=lambda item: len(item[1]["assistant_loss_mask"]))[0]
            row = train[longest]
            for j in range(2):
                value, receipt = backward(model, teacher, row, j, 2, 2)
                update.collect()
                if not math.isfinite(value.item()):
                    raise ArithmeticError("Nonfinite stress check")
            norm = torch.nn.utils.clip_grad_norm_(list(update.master.values()), 1., error_if_nonfinite=True)
            update.opt.zero_grad(set_to_none=True)
            emit(event="memory_probe", norm=norm.item(), optimizer_steps=0, **receipt)
    emit(event="validation", step=LIMIT, **evaluate(model, teacher, valid))
    metrics = evaluate(model, teacher, valid, count=128)
    emit(event="validation", step=LIMIT, **metrics)
    return dict(master={k: v.detach() for k, v in update.master.items()},
                optimizer=update.opt.state_dict(), transfer_codes=model.transfer_codes,
                exposure_sha256=digest(history), training_seconds=total, metrics=metrics, step=LIMIT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", required=True, choices=("A6000", "L40", "L40S"))
    args = p.parse_args()
    start = time.monotonic()
    info = device_info(args.gpu)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < 18 * 1024**3:
        raise OSError("Insufficient free space for the pilot checkpoint")

    def emit(**values):
        record = dict(wall_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), **values)
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (out / "events.jsonl").open("a") as stream:
            print(line, file=stream)

    emit(event="start", **info)
    data = args.root / "data/local-round1"
    with closing(RegeneratedRows(data / "train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(data / "validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(data, train, valid)
        order, audit = verify(args.root, train, valid)
        if digest(order) != ORDER or len(order) != STEPS * BATCH or train.short_completions:
            raise ValueError("Unexpected training order or unavailable assistant anchors")
        config = dict(audit=audit, device=info, model=asdict(CFG), train_sha256=train.sha256,
                      validation_sha256=valid.sha256, sampler="assistant", seed=SEED,
                      batch=BATCH, total_schedule=STEPS, pilot_steps=LIMIT)
        emit(event="verified", **config)
        teacher = target_model(snapshot(args.root))
        torch.manual_seed(SEED)
        model = DSpine(teacher, "cuda", CFG, chunk=64, share_frozen=True)
        state = pilot(train, valid, order, teacher, model, emit)
        atomic_save(out / "step64.pt", dict(config=config, **state))
        emit(event="complete", step=LIMIT, exposure_sha256=state["exposure_sha256"])


if __name__ == "__main__":
    main()
