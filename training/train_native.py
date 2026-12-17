"""Train native Qwen3-8B baseline objectives on regenerated assistant turns."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
import math
import random
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("eagle3", "peagle", "dflash", "dspark"), required=True)
    p.add_argument("--purpose", choices=("smoke", "study"), required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--deepspec-root", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--selection", type=Path)
    p.add_argument("--validation-prompts", type=int)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--stop-after-steps", type=int)
    p.add_argument("--retain-selected-only", action="store_true")
    p.add_argument("--profile-step", type=int, action="append", default=[])
    p.add_argument("--smoke-anchors", type=int)
    p.add_argument("--offload-activations", action="store_true")
    return p


def native_panel(rows, seed, limit):
    if limit is None:
        return range(len(rows)), None
    if not 1 <= limit <= len(rows):
        raise ValueError("The registered native validation panel exceeds the available turns")
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    indices = indices[:limit]
    picked = [rows[i] for i in indices]
    return indices, dict(seed=seed, total_source_turns=len(rows), source_sha256=rows.sha256,
                         ordered_ids=[r["id"] for r in picked],
                         native_eligible_ids=[r["id"] for r in picked if len(r["completion_ids"]) >= 2])


class ValidationProgress:
    """Save bounded native validation progress for one immutable candidate and panel."""
    def __init__(self, path, identity):
        from .candidate_retention import write_json
        self.path = path
        self.identity = identity
        self.write_json = write_json

    def load(self, total):
        if not self.path.exists():
            return 0, 0., 0., 0, 0
        value = json.loads(self.path.read_text())
        if value["identity"] != self.identity:
            raise ValueError("Partial validation belongs to different candidate weights, data or row order")
        cursor, numerator, denominator, positions, skipped = value["state"]
        if (type(cursor) is not int or not 0 <= cursor <= total or not math.isfinite(numerator)
                or not math.isfinite(denominator) or denominator < 0 or type(positions) is not int or positions < 0
                or type(skipped) is not int or not 0 <= skipped <= cursor):
            raise ValueError("Invalid native validation cursor or partial totals")
        return cursor,numerator,denominator,positions,skipped

    def save(self, state):
        self.write_json(self.path, {"identity":self.identity,"state":state})


def evaluate_panel(rows, indices, stopped, evaluate, progress=None, primary=True):
    start,numerator,denominator,supervised,skipped = progress.load(len(indices)) if progress else (0,0.,0.,0,0)
    for cursor in range(start,len(indices)):
        if stopped():
            if progress and primary:
                progress.save([cursor,numerator,denominator,supervised,skipped])
            return None
        row = rows[indices[cursor]]
        if len(row["completion_ids"]) < 2:
            skipped += 1
        else:
            seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "little")
            loss, weight, positions = evaluate(row,seed)
            if weight <= 0 or not math.isfinite(weight) or not math.isfinite(loss):
                raise ValueError(f"Native validation produced invalid objective terms for {row['id']}")
            numerator += loss * weight
            denominator += weight
            supervised += positions
        if progress and primary and ((cursor + 1) % 128 == 0 or cursor+1 == len(indices)):
            progress.save([cursor+1,numerator,denominator,supervised,skipped])
    if not denominator:
        raise ValueError("The selection panel has no valid transitions")
    return dict(selection_native_loss=numerator/denominator, prediction_weight=denominator,
                supervised_prediction_rows=supervised, selection_turns=len(indices),
                selection_eligible_turns=len(indices)-skipped, selection_skipped_one_token_turns=skipped)



def atomic_save(path, record):
    import torch
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            torch.save(record, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def json_save(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def run(args, stop):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoModelForCausalLM
    from .candidate_retention import CandidateRetention, sync_dir, write_json
    from .screened_inputs import checked_manifest
    from .training_measurements import StepClock, global_counts
    from .native_baselines import NativeObjective, PE_CONFIG, PE_RELEASE, VALIDATION_WEIGHT
    from .regenerated_rows import RegeneratedRows
    from .training_eligibility import EligibleTrainingTurns
    deep_revision = subprocess.check_output(["git", "-C", str(args.deepspec_root), "rev-parse", "HEAD"],
                                          text=True).strip()
    if deep_revision != "005e03b81cec38b7da6399833d609ee89a2587f2":
        raise ValueError("Unexpected DeepSpec source revision")
    subprocess.run(["git", "-C", str(args.deepspec_root), "diff", "--exit-code", "--quiet", "HEAD"], check=True)
    sys.path.insert(0, str(args.deepspec_root.resolve()))
    from deepspec.utils import BF16Optimizer
    from deepspec.utils.metrics import reset as reset_metrics

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if "H100" not in torch.cuda.get_device_name(device) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires an allocated H100 with BF16")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=device)
    else:
        with tempfile.NamedTemporaryFile(delete=False) as fd:
            rendezvous = fd.name
        os.unlink(rendezvous)
        dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1,
                                device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    if args.global_batch % world:
        raise ValueError("The effective global batch must be divisible by the number of ranks")
    if rank == 0:
        run_lock = (args.run_dir / ".training.lock").open("a")
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.barrier()
    snap = json.loads(args.teacher_snapshot.read_text())
    if snap["model_id"] != "Qwen/Qwen3-8B" or Path(snap["path"]).name != snap["revision"]:
        raise ValueError("Expected a pinned local Qwen3-8B snapshot")
    rev = snap["revision"]
    train = RegeneratedRows(args.train, split="train", revision=rev)
    val = RegeneratedRows(args.selection, split="validation_selection", revision=rev) if args.selection else None
    if val is not None and train.groups & val.groups:
        raise ValueError("The training and selection corpora share a group")
    study_screen = checked_manifest(train, val) if args.purpose == "study" else None
    training_turns = EligibleTrainingTurns(train) if study_screen else train
    steps_per_epoch = len(training_turns) // args.global_batch
    if not steps_per_epoch:
        raise ValueError("The training split must contain a full global batch")
    total_steps = args.epochs * steps_per_epoch
    checkpoint = args.run_dir / "latest.pt"
    signature = dict(format=1, method=args.method, purpose=args.purpose, teacher_revision=rev,
                     train_sha256=train.sha256, selection_sha256=(val.sha256 if val else None),
                     deep_revision=deep_revision,
                     spec_revision="3251ed020cfc954717c1d075d83dca8721713f0c", pe_config_revision=PE_RELEASE,
                     epochs=args.epochs, total_steps=total_steps, global_batch=args.global_batch,
                     world_size=world, seed=args.seed, lr=args.lr, smoke_anchors=args.smoke_anchors,
                     warmup_ratio=.04, precision="bf16", optimizer="DeepSpec BF16Optimizer",
                     train_turns=len(training_turns), train_conversations=(training_turns.receipt["eligible_conversations"]
                                                               if study_screen else train.conversation_count),
                     turns_omitted_per_epoch=len(training_turns) % args.global_batch,
                     native_validation_weight=VALIDATION_WEIGHT[args.method],
                     validation_aggregation="denominator-weighted mean of native per-turn losses",
                     validation_excludes_one_token_turns=True,
                     offline_feature_cache_bytes=0, offload_activations=args.offload_activations,
                     implementation_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), Path(__file__).with_name("native_baselines.py"),
                                      Path(__file__).with_name("regenerated_rows.py"),
                                      Path(__file__).with_name("training_eligibility.py"),
                                      Path(__file__).with_name("training_measurements.py"),
                                      Path(__file__).with_name("candidate_retention.py"),
                                      Path(__file__).with_name("screened_inputs.py"), PE_CONFIG)})
    if args.purpose == "study":
        signature["screened_export"] = study_screen
        signature["training_eligibility"] = training_turns.receipt
    panel_indices, panel_record = native_panel(val, args.seed, args.validation_prompts) if val is not None else ([], None)
    if panel_record is not None:
        signature["native_validation_panel"] = panel_record
    signature["retain_selected_only"] = args.retain_selected_only
    retention = CandidateRetention(args.run_dir, args.retain_selected_only and rank == 0)
    signature_file = args.run_dir / "run.json"
    if signature_file.exists() and json.loads(signature_file.read_text()) != signature:
        raise ValueError("The requested run differs from the stored experiment")
    if rank == 0:
        json_save(signature_file, signature)
    torch.manual_seed(args.seed)
    teacher = AutoModelForCausalLM.from_pretrained(
        snap["path"], local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    objective = NativeObjective(args.method, teacher, args.deepspec_root, snap["path"],
                                smoke_anchors=args.smoke_anchors).to(device, torch.bfloat16)
    trainable = [p for p in objective.parameters() if p.requires_grad]
    model = (DistributedDataParallel(objective, device_ids=[local_rank], broadcast_buffers=False)
             if world > 1 else objective)
    opt = BF16Optimizer(objective, lr=args.lr, total_steps=total_steps, warmup_ratio=.04, weight_decay=0.)
    completed, selected_epoch = 0, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if saved["signature"] != signature:
            raise ValueError("Checkpoint identity mismatch")
        opt.load_state_dict(saved["optimizer"])
        completed, selected_epoch = saved["steps"], saved["validated_epochs"]
        del saved
    if rank == 0:
        print(json.dumps(dict(event="ready", method=args.method, total_params=sum(p.numel() for p in objective.parameters()),
                              trainable_params=sum(p.numel() for p in trainable), restored_steps=completed,
                              tap_layer_output_indices=objective.taps, **{"teacher_revision":rev})), flush=True)

    def save():
        if rank == 0:
            atomic_save(checkpoint, dict(signature=signature, optimizer=opt.state_dict(),
                                         steps=completed, validated_epochs=selected_epoch))
            if args.retain_selected_only:
                sync_dir(args.run_dir)
                retention.prune(args.run_dir / "selected.json", selected_epoch)
        dist.barrier()

    def stopped():
        flag = torch.tensor([int(stop[0])], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def loss_for(row, row_seed, training):
        torch.manual_seed(row_seed)
        batch = objective.features(teacher, row, device)
        offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if training and args.offload_activations else nullcontext()
        with offload:
            loss = model(batch)
        reset_metrics()
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite objective for {row['id']}")
        return loss

    def validate(epoch):
        # Each rank evaluates the same examples so the native DSpark loss collectives
        # retain their single-example normalization even when training uses DDP.
        path = args.run_dir / f"epoch-{epoch:02d}.pt"
        if rank == 0:
            retention.reserve(path.name)
        if rank == 0 and not path.exists():
            weights = {k: p.detach().cpu() for k, p in objective.draft.named_parameters() if p.requires_grad}
            atomic_save(path, dict(weights=weights, method=args.method, signature=signature, epoch=epoch))
        dist.barrier()
        if val is None:
            return True
        model.eval()
        def evaluate(row, seed):
            loss = float(loss_for(row, seed, False))
            return loss, float(objective.validation_weight), int(objective.last_work["supervised_prediction_rows"])
        progress = None
        if args.purpose == "study" and args.validation_prompts is None:
            from .candidate_retention import sha_file
            # The complete ordered source bytes bind every row ID and target token.
            identity = {"candidate_sha256":sha_file(path), "epoch":epoch, "selection_sha256":val.sha256,
                        "panel_order":"complete verified source order", "turns":len(panel_indices),
                        "run_sha256":sha_file(signature_file), "weight_unit":VALIDATION_WEIGHT[args.method]}
            progress = ValidationProgress(args.run_dir / f"epoch-{epoch:02d}-validation-progress.json",identity)
        with torch.no_grad():
            summary = evaluate_panel(val, panel_indices, stopped, evaluate, progress, primary=rank==0)
        model.train()
        if summary is None:
            return False
        if rank == 0:
            result = dict(epoch=epoch, weight_unit=VALIDATION_WEIGHT[args.method],
                          candidate=path.name, **summary)
            retention.validated(path.name, {**result, "selection_sha256": val.sha256,
                                            "row_rng": "little-endian first eight SHA256 bytes of row ID"})
            write_json(path.with_suffix(".json"), result)
            best = args.run_dir / "selected.json"
            if not best.exists() or result["selection_native_loss"] < json.loads(best.read_text())["selection_native_loss"]:
                write_json(best, result)
        return True

    launch_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}/{time.time_ns()}"
    start = time.monotonic()
    current_epoch = None
    while True:
        if completed and completed % steps_per_epoch == 0 and selected_epoch < completed // steps_per_epoch:
            if not validate(completed // steps_per_epoch):
                save()
                return 75
            selected_epoch = completed // steps_per_epoch
            save()
        if completed >= total_steps or (args.stop_after_steps and completed >= args.stop_after_steps):
            break
        if stopped():
            save()
            return 75
        epoch, batch_index = divmod(completed, steps_per_epoch)
        if epoch != current_epoch:
            gen = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(len(training_turns), generator=gen).tolist()
            current_epoch = epoch
        accumulation = args.global_batch // world
        avg_loss = torch.zeros((), device=device)
        clock = StepClock(device, completed + 1 in args.profile_step)
        work = Counter()
        for micro in range(accumulation):
            offset = batch_index * args.global_batch + world * micro + rank
            row = training_turns[order[offset]]
            with model.no_sync() if world > 1 and micro + 1 < accumulation else nullcontext():
                loss = loss_for(row, args.seed + epoch * len(training_turns) + offset, True)
                (loss / accumulation).backward()
            avg_loss += loss.detach() / args.global_batch
            teacher_rows = len(row["prompt_ids"]) + len(row["completion_ids"])
            work.update(objective.last_work)
            work.update(turn_exposures=1, input_tokens=teacher_rows, assistant_input_tokens=len(row["completion_ids"]),
                        teacher_token_rows=teacher_rows, teacher_backbone_calls=1)
            if stopped():
                # Checkpoints contain master weights and optimizer moments only. On resume,
                # deterministic per-turn seeds replay the unfinished accumulation from its start.
                clock.cancel()
                save()
                return 75
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        if args.purpose == "smoke" and grad_norm.item() <= 0:
            raise RuntimeError("The smoke batch produced no draft gradient")
        used_lr = opt.get_learning_rate()
        opt.step()
        completed += 1
        dist.all_reduce(avg_loss)
        timing = clock.finish()
        timings = [None] * world
        dist.all_gather_object(timings, timing)
        work = global_counts(work, device, dist)
        if rank == 0:
            receipt = dict(event="optimizer_step", step=completed, launch_id=launch_id, native_loss=float(avg_loss),
                                  grad_norm=float(grad_norm), lr=used_lr, assistant_tokens=work["assistant_input_tokens"],
                                  training_work=work, gpu_training_timing=timings,
                                  peak_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic()-start)
            with (args.run_dir / "optimizer-work.jsonl").open("a") as metrics:
                print(json.dumps(receipt), file=metrics, flush=True)
            print(json.dumps(receipt), flush=True)
        if completed % args.save_every == 0 or completed % steps_per_epoch == 0:
            save()
    save()
    if rank == 0:
        print(json.dumps(dict(event="step_limit" if completed < total_steps else "complete",
                              completed=completed, scheduled=total_steps, purpose=args.purpose)), flush=True)
    return 0


def main():
    p = parser()
    args = p.parse_args()
    if min(args.epochs, args.global_batch, args.lr, args.save_every) <= 0:
        p.error("Training dimensions and learning rate must be positive")
    if args.purpose == "study" and (not args.selection or args.smoke_anchors is not None):
        p.error("Study runs require the selection partition and the native method's anchor count")
    if args.retain_selected_only and args.selection is None:
        p.error("Selected-only retention requires a selection corpus")
    if args.smoke_anchors is not None and args.smoke_anchors < 1:
        p.error("Smoke anchor count must be positive")
    if args.stop_after_steps is not None and args.stop_after_steps < 1:
        p.error("Stop-after-steps must be positive")
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    try:
        return run(args, stop)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
