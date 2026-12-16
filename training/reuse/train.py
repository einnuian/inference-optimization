"""Random-initialization compact MTP study. No released drafter weights are loaded."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import fcntl
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time
import uuid

import torch

from ..candidate_retention import sha_file, sync_dir, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from . import accumulation, dspark_updates, matched_round1
from .artifacts import device_info, digest, panel, read, snapshot, target_model
from .compact import Compact, CompactDraft, Config
from .overlap import OverlapDraft, backward_turn, sample_positions
from .pilot import append, run_one
from .revisit import PASSES, RULES, TURNS, check_pass, schedule
from .selection import FEATURES, selection_panel, selection_score, validate_rollout
from .supervision import backward_prefix, distill, selection, validation_cut

DATA_SHA = "396851d9209466a7e29e0ec9f8109e77cb5c21bdd7d6ea41a91f280dc9a0988e"
SEED = 42
BATCH = accumulation.REFERENCE
ANCHORS = 64
STEPS = 2304
MILESTONES = (0, 32, 128, 256, 512, 1024, 1536, 2048, STEPS)
STOP = False
TIME_WARNING = False


def request_stop(sig=None, *_):
    global STOP, TIME_WARNING
    STOP = True
    TIME_WARNING = sig == signal.SIGUSR1


def atomic_save(path, payload):
    if shutil.disk_usage(path.parent).free < 4 * 1024**3:
        raise OSError("Insufficient shared scratch space for a safe checkpoint")
    temp = path.with_suffix(f".{os.getpid()}.partial")
    try:
        with temp.open("xb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def learning_rate(step, total=STEPS):
    if step <= 64:
        return 4e-4 * step / 64
    return 4e-5 + 1.8e-4*(1+math.cos(math.pi*(step-64)/(total-64)))


def check_data(folder, train, valid):
    manifest = read(folder / "manifest.json")
    if sha_file(folder / "manifest.json") != DATA_SHA or train.groups & valid.groups:
        raise ValueError("Changed training data or overlapping validation groups")
    if (len(train), len(valid)) != (18618, 2098):
        raise ValueError("Unexpected split sizes")
    for rows in [train, valid]:
        if rows.sha256 != manifest["files"][rows.path.name]:
            raise ValueError("Split contents have changed")


def describe(v):
    loss, kl, top1, n1, top2, n2, rows, mass = v.tolist()
    return dict(loss=loss, kl=kl, first=[int(top1), int(n1)], second=[int(top2), int(n2)],
                supervised=int(rows), weight=mass)


@torch.no_grad()
def validate(model, target, rows, mode):
    """Identical clean positions to the previous 128-turn correction screen."""
    model.eval()
    values = []
    for index in selection(rows, 128):
        if STOP:
            return None
        row = rows[index]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, stats = distill(model, target, row, validation_cut(row, index), mode)
        values.append(stats)
    v = torch.stack(values).sum(0)
    v[:2] /= len(values)
    return describe(v)


def recipe(mode, gpu, order):
    return dict(model=asdict(Config()), mode=mode, teacher=TARGET, data=DATA_SHA,
                seed=SEED, order=digest(order), batch=BATCH, anchors=ANCHORS, steps=STEPS,
                gpu=gpu, release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__))


def restore_or_start(folder, model, optimizer, signature):
    path = folder / "last.pt"
    if not path.exists():
        return dict(step=0, best=None, rows=0, tokens=0, validated=-1)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if signature != ck["signature"]:
        raise RuntimeError("The saved training run used different inputs")
    model.load_state_dict(ck["model"], strict=True)
    optimizer.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["rng"])
    if "cuda_rng" in ck:
        torch.cuda.set_rng_state(ck["cuda_rng"])
    if ck["progress"]["best"] is not None and not candidate(folder, ck["progress"]["best"]).is_file():
        raise ValueError("Missing selected weights")
    return ck["progress"]


def candidate(folder, best):
    return folder / f"candidate-{best['step']:04d}.pt"


def persist(path, signature, progress, model, optimizer):
    state = dict(signature=signature, progress=progress, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), rng=torch.get_rng_state())
    if next(model.parameters()).is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state()
    atomic_save(path, state)


def train(args, target, train, valid, identity, *, intervention=None):
    match = getattr(args, "match_round1", False)
    if match:
        matched_round1.validate(args)
        if intervention is not None:
            raise ValueError("The round-one comparison requires the original replies")
    torch.manual_seed(SEED)
    overlap = args.mode in ("overlap", "detached")
    pilot = args.gpu == "cpu"
    depth = getattr(args, "capacity", None)
    wide_prefix = args.mode == "prefix" and not pilot and args.anchors == 512
    spaced = getattr(args, "sampler", None) == "spread"
    continuation = getattr(args, "continuation", None)
    gate = getattr(args, "gate", None)
    init_seed = getattr(args, "init_seed", None)
    architecture = bool(continuation or gate)
    rollout = pilot or overlap or depth is not None or wide_prefix or spaced or architecture
    device = "cpu" if pilot else "cuda"
    if init_seed is not None:
        from .initialization import draw
        model, initial = draw(init_seed, continuation)
    elif gate:
        from .gated import Gated
        model = Gated(gate)
    elif continuation:
        from .continuation import Continuation
        model = Continuation(continuation)
    else:
        model = OverlapDraft() if overlap else Compact()
    if depth is not None:
        from .capacity import deepen
        deepen(model)
    model = model.to(device)
    count = sum(p.numel() for p in model.parameters())
    transfer = getattr(args, "dspark_recipe", False)
    if transfer:
        from .artifacts import source
        sampler, factory = dspark_updates.components(source(args.root))
        opt = dspark_updates.optimizer(factory, model.bfloat16())
        order = dspark_updates.order()
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate(1), betas=(0.9, 0.95),
                                weight_decay=0.01, fused=not pilot)
        if match:
            order, audit = matched_round1.verify(args.root, train, valid)
            print("MATCHED", audit, flush=True)
        else:
            order = selection(train, STEPS * BATCH)
    repeat = getattr(args, "revisit", None)
    visits = schedule(order, repeat, SEED) if repeat else None
    milestones = set(MILESTONES)
    batch = getattr(args, "turns_per_update", BATCH)
    scale = 1
    if transfer:
        milestones = set(dspark_updates.MILESTONES)
    elif batch != BATCH:
        scale, milestones = accumulation.schedule(batch, milestones)
    fixed_steps = dspark_updates.KEEP if transfer else tuple(s//scale for s in (256, 1024, 2048))
    if visits:
        order = visits.order
        milestones.update(p*TURNS//BATCH for p in range(1, PASSES+1))
    sig = dict(recipe(args.mode, args.gpu, order), limit=args.limit)
    control_groups = None
    if match:
        fixed_steps = matched_round1.register(args, sig, audit, scale)
        milestones = set(fixed_steps)
        if batch == matched_round1.REFERENCE_BATCH:
            from .update_inputs import control, verify_record
            sig["batches"], control_groups = control(args.update_inputs, audit)
    if init_seed is not None:
        sig.update(init_seed=init_seed, initial_sha256=initial)
    if gate:
        sig["gate"] = gate
    if continuation:
        sig["continuation"] = continuation
    if depth is not None:
        sig.update(model=asdict(model.c), capacity=depth)
    if visits:
        sig["revisit"] = visits.signature()
    if rollout:
        if intervention is not None:
            raise ValueError("Use the original order for matched new runs")
        sig.update(anchors=args.anchors, sampler=args.sampler, selection=FEATURES,
                   gpu="cpu" if pilot else "A6000|l40|l40s", chunk=args.chunk)
        if wide_prefix and continuation:
            from .continuation import DENSE_POOL
            sig["gpu"] = DENSE_POOL
        if transfer:
            fields = dspark_updates.signature()
            if sig["order"] != fields["order"] or batch != fields["batch"]:
                raise ValueError("Unexpected reference training order or accumulation length")
            sig.update(fields)
        elif batch != BATCH:
            sig.update(accumulation.signature(batch))
            accumulation.verify(sig)
        panel_rows = selection_panel(args.features, valid, device)
    if intervention is not None:
        if intervention != train.provenance or not (args.out/"last.pt").is_file():
            raise ValueError("A matched continuation must start from the verified parent")
        sig["intervention"] = intervention
    folder = args.out
    progress = restore_or_start(folder, model, opt, sig)
    print("TRAIN", count, progress, flush=True)
    initial_step = progress["step"]
    stem = f"{identity['slurm']}-{uuid.uuid4().hex[:8]}"
    write_json(folder / f"run-{stem}.json", dict(runtime=identity, trainable=count,
               signature=sig, initial_progress=progress.copy()))
    with (folder / f"curve-{stem}.jsonl").open("x") as log:
        while True:
            step = progress["step"]
            if visits and not pilot:
                check_pass(progress, BATCH)
            if step in milestones and progress["validated"] != step and not STOP:
                if rollout:
                    metrics = validate_rollout(model, target, panel_rows, lambda: STOP)
                else:
                    metrics = validate(model, target, valid, args.mode)
                if metrics:
                    append(log, dict(step=step, validation=metrics))
                    print("VALID", step, metrics, flush=True)
                    score = selection_score(metrics)
                    if not math.isfinite(metrics["mean"] if rollout else metrics["loss"]):
                        raise FloatingPointError("Nonfinite validation loss")
                    previous = progress["best"]
                    if previous is None or score > previous["score"]:
                        progress["best"] = dict(step=step, score=score, metrics=metrics)
                        # Publish the new candidate before replacing the resume pointer.
                        atomic_save(candidate(folder, progress["best"]), dict(
                            signature=sig, model=model.state_dict(), best=progress["best"]))
                    save_final = (architecture or init_seed is not None) and step == args.limit
                    if (rollout or match) and (step in fixed_steps or save_final):
                        # Preserve predeclared exposures in addition to the selected weights.
                        fixed = folder / f"fixed-{step:04d}.pt"
                        atomic_save(fixed, dict(signature=sig, model=model.state_dict(),
                                    best=dict(step=step, score=score, metrics=metrics)))
                    progress["validated"] = step
                    persist(folder / "last.pt", sig, progress, model, opt)
                    if previous is not None and previous != progress["best"]:
                        candidate(folder, previous).unlink(missing_ok=True)
            if STOP:
                persist(folder / "last.pt", sig, progress, model, opt)
                if (match or (wide_prefix and continuation)) and TIME_WARNING and step > initial_step:
                    print("Saved step", step, "before requesting another allocation", flush=True)
                    subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)
                raise SystemExit(75)
            if step == args.limit:
                break
            if transfer and args.pause_after is not None and step >= args.pause_after:
                print("PAUSED", step, "updates on the full DeepSpec schedule", flush=True)
                raise SystemExit(0)
            if step and (transfer or (step*scale) % (32 if rollout else 128) == 0) and step not in milestones:
                persist(folder / "last.pt", sig, progress, model, opt)
            model.train()
            if transfer:
                lr = opt.get_learning_rate()
                model.zero_grad(set_to_none=True)
            else:
                lr = learning_rate((step+1)*scale, matched_round1.STEPS if match else STEPS)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
            stats = []
            tokens = anchors = 0
            begin = time.perf_counter()
            for cursor in range(step*batch, (step+1)*batch):
                if STOP:
                    break
                row = train[order[cursor]]
                if overlap:
                    length = len(row["completion_ids"])
                    if transfer:
                        cuts = dspark_updates.sample(sampler, row, cursor, device)
                    elif visits:
                        cuts = visits.cuts(cursor, length)
                    else:
                        cuts = sample_positions(length, args.anchors, SEED, cursor, args.sampler)
                    summary = backward_turn(model, target, row, cuts, batch, args.chunk,
                                            separate=args.mode == "detached")
                    anchors += len(cuts)
                elif wide_prefix:
                    cuts = sample_cuts(len(row["completion_ids"]), args.anchors, SEED, cursor)
                    summary = backward_prefix(model, target, row, cuts, batch, args.chunk)
                    anchors += len(cuts)
                else:
                    # CPU pilots cross the two objectives with the same nested starts.
                    cap = args.anchors if pilot else ANCHORS
                    if spaced:
                        from .spacing import spread
                        cuts = spread(len(row["completion_ids"]), SEED, cursor)
                        anchors += len(cuts)
                    else:
                        cuts = sample_cuts(len(row["completion_ids"]), cap, SEED, cursor)
                        if architecture or init_seed is not None:
                            anchors += len(cuts)
                    with torch.autocast(device, dtype=torch.bfloat16):
                        loss, summary = distill(model, target, row, cuts, args.mode)
                    (loss / batch).backward()
                tokens += len(row["prompt_ids"]) + len(row["completion_ids"])
                stats.append(summary)
            if STOP:  # No update occurred. Resume from the start of the interrupted batch.
                continue
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            v = torch.stack(stats).sum(0)
            if overlap:
                v[:5] /= batch
                loss, ce, l1, bce, error, rows, mass = v.tolist()
                metrics = dict(loss=loss, ce=ce, l1=l1, confidence_bce=bce, overlap_mae=error,
                               supervised=int(rows), weight=mass, anchors=anchors)
                progress["anchors"] = progress.get("anchors", 0) + anchors
            else:
                v[:2] /= batch
                metrics = describe(v)
                if wide_prefix or spaced or architecture or init_seed is not None:
                    metrics["anchors"] = anchors
                    progress["anchors"] = progress.get("anchors", 0) + anchors
            if not math.isfinite(metrics["loss"]):
                raise FloatingPointError("Nonfinite training loss")
            opt.step()
            if not pilot:
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-begin
            progress.update(step=step+1, rows=progress["rows"] + metrics["supervised"],
                            tokens=progress["tokens"] + tokens)
            record = dict(step=step+1, train=metrics, lr=lr, norm=float(norm), tokens=tokens,
                          seconds=elapsed, max_bytes=None if pilot else torch.cuda.max_memory_allocated())
            record["turns"] = (step+1)*batch
            if control_groups is not None:
                verify_record(record, step+1, batch, control_groups[step])
            append(log, record)
            if transfer or step < 2 or ((step+1)*scale) % 32 == 0:
                print("UPDATE", record, flush=True)
    if init_seed is not None or (pilot and architecture and args.anchors == 512):
        from .initialization import check_counts
        check_counts(args.anchors, progress)
    if spaced or (architecture and args.anchors == 64):
        from .spacing import verify_exposure
        verify_exposure(progress)
    if wide_prefix:
        check_prefix_counts(progress)
    if batch != BATCH and not transfer and not match:
        accumulation.check_counts(sig, progress)
    if depth is not None:
        from .capacity import check_progress
        check_progress(depth["parent"], progress)
    if match:
        matched_round1.check_counts(progress, sig)
    chosen = candidate(folder, progress["best"])
    best = torch.load(chosen, map_location="cpu", weights_only=True)
    if best["signature"] != sig or best["best"] != progress["best"]:
        raise ValueError("Selected weights and validation evidence disagree")
    model.load_state_dict(best["model"], strict=True)
    if not (folder / "selected.pt").exists():
        os.link(chosen, folder / "selected.pt")
    if not os.path.samefile(chosen, folder / "selected.pt"):
        raise ValueError("Selected checkpoint changed")
    record = dict(progress=progress, signature=sig, selected_sha256=sha_file(folder / "selected.pt"))
    if architecture or init_seed is not None:
        record["fixed_sha256"] = sha_file(folder/f"fixed-{args.limit:04d}.pt")
    if match:
        record["epoch_files"] = {step: sha_file(folder/f"fixed-{step:04d}.pt") for step in fixed_steps}
    write_json(folder / "trained.json", record)
    return model.eval().bfloat16()


def evaluate(folder, target, model, path, identity):
    warm, cases = panel(path, 10, 128)
    eos = set(read(path / "generation_config.json")["eos_token_id"])
    rules = ["serial", "fresh", "repair", "supported"]
    def run(rule, prompt, cap):
        draft = None if rule == "serial" else CompactDraft(model, target, rule)
        return run_one(target, draft, rule, prompt, cap, eos)
    for rule in rules:
        run(rule, warm[0][1], 32)
    file = folder / f"development-{uuid.uuid4().hex[:8]}.jsonl"
    with file.open("x") as stream:
        for rep in range(2):
            for label, prompt in (cases if rep == 0 else reversed(cases)):
                order = rules[:]
                random.Random(label).shuffle(order)
                for rule in (order if rep == 0 else reversed(order)):
                    if STOP:
                        raise SystemExit(75)
                    result = run(rule, prompt, 128)
                    append(stream, dict(prompt=label, repeat=rep, policy=rule,
                                        key="target" if rule == "serial" else "compact", **result))
    write_json(folder / "evaluated.json", dict(file=file.name, sha256=sha_file(file),
               selected_sha256=sha_file(folder / "selected.pt"), gpu=identity))


def check_prefix_counts(progress):
    """Coverage job 14373435 counted these labels before training."""
    if (progress["step"], progress["validated"], progress["anchors"], progress["rows"],
            progress["tokens"]) != (STEPS, STEPS, 7_639_710, 53_198_004, 28_875_903):
        raise ValueError("The 512-start run changed the registered training exposure")


def validate_recipe(args):
    if bool(getattr(args, "update_inputs", None)) != bool(getattr(args, "matched_accumulation", False)):
        raise ValueError("Use the frozen schedule only with the 512-reply control")
    if getattr(args, "match_round1", False):
        return matched_round1.validate(args)
    if getattr(args, "matched_accumulation", False):
        raise ValueError("Use --matched-accumulation with --match-round1")
    if args.gpu in ("H100", "H100-PCIe") and not getattr(args, "continuation", None):
        raise ValueError("Select the matched comparison or a dense architecture run on H100")
    if getattr(args, "init_seed", None) is not None:
        from .initialization import check_options
        return check_options(args)
    if any(getattr(args, k, None) is not None for k in ("continuation", "gate")):
        from .continuation import validate
        return validate(args)
    if getattr(args, "sampler", None) == "spread":
        if (args.mode != "prefix" or args.anchors != ANCHORS or args.chunk != 64 or not args.features
                or args.gpu not in ("cpu", "A6000", "L40", "L40S")
                or args.limit != (256 if args.gpu == "cpu" else STEPS)
                or getattr(args, "turns_per_update", BATCH) != BATCH
                or any(getattr(args, flag, None) for flag in (
                    "dspark_recipe", "capacity", "capacity_replay", "revisit"))
                or getattr(args, "pause_after", None) is not None):
            raise ValueError("Spacing requires the unmodified 64-start prefix training schedule")
        return
    if getattr(args, "dspark_recipe", False):
        return dspark_updates.validate(args)
    if getattr(args, "pause_after", None) is not None:
        raise ValueError("Only the DeepSpec transfer supports a planned pause")
    if getattr(args, "turns_per_update", BATCH) != BATCH:
        return accumulation.validate(args)
    if args.limit not in (256, STEPS):
        raise ValueError("Use the original update limit for batches of eight")
    if getattr(args, "capacity", None) is not None:
        from .capacity import OPTIONS, winner
        if (args.gpu == "cpu" or not args.features or args.limit != STEPS or args.chunk != 64
                or args.sampler != "matched" or
                (args.mode,args.anchors,args.revisit) != OPTIONS[winner(args.capacity)]):
            raise ValueError("Depth test changed the selected recipe")
    if getattr(args, "revisit", None) is not None:
        if (args.revisit not in RULES or args.mode != "overlap" or args.gpu == "cpu"
                or args.anchors != ANCHORS or args.chunk != 64 or args.sampler != "matched"
                or BATCH * STEPS != TURNS * PASSES):
            raise ValueError("Nine passes require the matched 64-start overlap schedule")
    if args.mode == "detached" and (args.gpu != "cpu" or args.sampler != "matched"):
        raise ValueError("Separate confidence gradients only in a matched CPU pilot")
    if args.gpu == "cpu":
        if (args.mode not in ("prefix", "overlap", "detached") or not args.features or args.limit != 256
                or args.anchors not in (64, 512) or args.chunk != 64
                or args.sampler != "matched" and (args.sampler != "assistant" or args.mode != "overlap"
                                                   or args.anchors != 512)):
            raise ValueError("CPU pilots require a registered 256-step arm and a common validation panel")
    elif args.mode == "prefix" and args.anchors == 512:
        if (args.gpu not in ("A6000", "L40", "L40S") or not args.features or args.limit != STEPS
                or args.chunk != 64 or args.sampler != "matched"
                or getattr(args, "capacity", None) is not None):
            raise ValueError("Use all 2,304 matched prefix updates with the pinned validation panel")
    elif args.mode == "overlap" or getattr(args, "capacity", None) is not None:
        if not args.features or args.limit != STEPS:
            raise ValueError("The new GPU objective requires the frozen panel and a full schedule")
    elif args.features or args.anchors != ANCHORS or args.sampler != "matched" or args.chunk != 64:
        raise ValueError("The original controls use fixed inputs")


def entry():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=("A6000", "L40", "L40S", "H100", "H100-PCIe", "cpu"), required=True)
    parser.add_argument("--match-round1", action="store_true")
    parser.add_argument("--update-inputs", type=Path)
    parser.add_argument("--matched-accumulation", action="store_true",
                        help="Accumulate 512 replies per update in the two-pass Compact control")
    parser.add_argument("--mode", choices=("prefix", "uniform", "overlap", "detached", "capacity"), required=True)
    parser.add_argument("--capacity-replay", type=Path)
    from .continuation import VARIANTS
    parser.add_argument("--continuation", choices=VARIANTS)
    parser.add_argument("--gate", choices=("context", "token"))
    parser.add_argument("--init-seed", type=int, help="Change only the CPU pilot's initial weights")
    parser.add_argument("--anchors", type=int, choices=(64, 128, 256, 512), default=64)
    parser.add_argument("--chunk", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--sampler", choices=("matched", "assistant", "spread"), default="matched")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--revisit", choices=RULES)
    parser.add_argument("--turns-per-update", type=int, choices=(BATCH, *accumulation.BATCHES), default=BATCH)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--dspark-recipe", action="store_true")
    parser.add_argument("--pause-after", type=int, choices=dspark_updates.KEEP)
    args = parser.parse_args()
    try:
        if args.mode == "capacity":
            from .capacity import configure
            configure(args)
            print("DEPTH", args.capacity, flush=True)
        elif args.capacity_replay is not None:
            raise ValueError("Use the depth comparison with a selection replay")
        validate_recipe(args)
    except ValueError as error:
        parser.error(str(error))
    pilot = args.gpu == "cpu"
    has_panel = bool(args.features) or args.match_round1
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    data = args.root / "data/local-round1"
    with (args.out / "lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "evaluated.json").exists() or (
                has_panel and (args.out / "trained.json").is_file()):
            return
        if pilot:
            import platform
            identity = dict(slurm=os.environ["SLURM_JOB_ID"], host=platform.node(), device="cpu",
                            threads=torch.get_num_threads(), torch=str(torch.__version__),
                            release=os.environ["REUSE_COMMIT"], target=TARGET)
        else:
            identity = device_info(args.gpu)
        print("RUNTIME", identity, flush=True)
        with closing(RegeneratedRows(data / "train.jsonl", split="train", revision=TARGET)) as train_rows, \
                closing(RegeneratedRows(data / "validation-selection.jsonl",
                                        split="validation_selection", revision=TARGET)) as val_rows:
            check_data(data, train_rows, val_rows)
            path = snapshot(args.root)
            target = target_model(path, device="cpu", disable_mmap=True) if pilot else target_model(path)
            model = train(args, target, train_rows, val_rows, identity)
            if has_panel:
                # Only the shared, fixed-order verification benchmark ranks inference speed.
                print("TRAINED", read(args.out / "trained.json")["progress"], flush=True)
                return
            gc_after_training()
            evaluate(args.out, target, model, path, identity)


def gc_after_training():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    entry()
