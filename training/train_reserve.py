"""Train B on regenerated Qwen responses and on-policy four-round branches."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import time

import torch

from .regenerated_rows import RegeneratedRows
from .training_eligibility import EligibleTrainingTurns
from .reserve_b import ReserveB, ReserveConfig
from .reserve_rollout import train_cycle
from .refresh_warmup import distill_turn
from .reserve_teacher import QwenBranchTeacher
from .training_measurements import StepClock
from .candidate_retention import CandidateRetention, sync_dir, write_json
from .screened_inputs import checked_manifest
from .study_candidates import StudyCandidates
from .reserve_continuation import inspect_parent, training_cursor


def data_cursor(step, micro, accumulation, warmup_steps, joint_cursor_start_step):
    if step >= warmup_steps and joint_cursor_start_step is not None:
        step = joint_cursor_start_step + (step - warmup_steps)
    return step * accumulation + micro


def output_cap(prompt, requested, limit=8192):
    available = limit - len(prompt)
    if available < 1:
        raise ValueError("The supplied prefix already fills the context window")
    return min(requested, available)


class TrainingRows(RegeneratedRows):
    """Shuffle the shared regenerated train corpus once per epoch."""
    def __init__(self, path, revision, seed):
        super().__init__(path, split="train", revision=revision)
        self.training_indices = range(len(self))
        self.seed = seed
        self.permutation = None
        self.epoch = None

    def row_for(self, cursor):
        epoch, row_idx = divmod(cursor, len(self.training_indices))
        if epoch != self.epoch:
            self.permutation = list(range(len(self.training_indices)))
            random.Random(self.seed + epoch).shuffle(self.permutation)
            self.epoch = epoch
        return self[self.training_indices[self.permutation[row_idx]]]

    def anchor(self, cursor):
        row = self.row_for(cursor)
        # A known response prefix ends immediately before a randomly chosen assistant token.
        preceding = random.Random(f"{self.seed}/{cursor}/anchor").randrange(len(row["completion_ids"]))
        return row["prompt_ids"] + row["completion_ids"][:preceding], row["id"], preceding


def atomic_checkpoint(path, record):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        torch.save(record, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


@contextmanager
def exclusive_run(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".train.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purpose", choices=["qualification", "study"], default="qualification")
    parser.add_argument("--teacher-snapshot", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-rows", type=Path)
    parser.add_argument("--validation-prompts", type=int,
                        help="Fixed count from validation_selection; default uses every turn")
    parser.add_argument("--warmup-input", choices=["proposals", "teacher_forced"], default="proposals")
    parser.add_argument("--refresh-anchors", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--joint-steps", type=int, required=True)
    parser.add_argument("--joint-loss", choices=["reached", "all_proposed"], default="reached")
    parser.add_argument("--joint-cursor-start-step",type=int,help="Register the first data step used by the joint phase")
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--clip", type=float, default=1.)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--retain-selected-only", action="store_true")
    parser.add_argument("--row-milestone",type=int,action="append",default=[])
    parser.add_argument("--profile-step", type=int, action="append", default=[])
    parser.add_argument("--checkpoint-step", type=int, action="append", default=[],
                        help="Local update at which to retain weights and run validation")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--decode", choices=["greedy", "stochastic", "alternating"], default="alternating")
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--mode", choices=["recurrent", "stop_reserve_grad", "matched_fresh", "always_refresh"],
                        default="recurrent")
    parser.add_argument("--states", choices=[7, 16], type=int, default=16)
    parser.add_argument("--full-head", action="store_true")
    parser.add_argument("--global-context", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fork-from", type=Path, help="Completed parent model and optimizer checkpoint")
    parser.add_argument("--fork-sha256", help="Expected SHA-256 of the immutable parent checkpoint")
    parser.add_argument("--fork-source-change", action="append", default=[],
                        help="Reviewed source filename changed or added since the parent; repeat for each")
    args = parser.parse_args()
    if bool(args.fork_from) != bool(args.fork_sha256):
        parser.error("Pass --fork-from and --fork-sha256 together")
    if args.fork_source_change and args.fork_from is None:
        parser.error("--fork-source-change requires --fork-from")
    if args.fork_from and (args.purpose != "study" or args.warmup_steps != 0
                           or args.joint_cursor_start_step is not None):
        parser.error("A checkpoint fork requires a study with zero warmup and an inherited joint data cursor")
    if (args.checkpoint_step != sorted(set(args.checkpoint_step))
            or any(not 1 <= n <= args.warmup_steps + args.joint_steps for n in args.checkpoint_step)):
        parser.error("Pass unique increasing --checkpoint-step values within the local training schedule")
    if args.checkpoint_step and args.validation_rows is None:
        parser.error("Explicit candidate checkpoints require --validation-rows")
    if args.joint_cursor_start_step is not None and (args.purpose!="study" or not 0 <= args.joint_cursor_start_step <= args.warmup_steps):
        parser.error("The explicit joint cursor must index a completed study warmup step")
    if args.row_milestone != sorted(set(args.row_milestone)) or any(x < 1 for x in args.row_milestone):
        parser.error("Pass unique increasing positive --row-milestone values")
    if args.row_milestone and args.purpose != "study":
        parser.error("Supervised-row milestones belong to study runs")
    if args.purpose == "study" and args.retain_selected_only:
        parser.error("Study candidates must remain available until paired checkpoint selection finishes")
    if args.refresh_anchors < 1 or (args.warmup_input == "proposals" and args.refresh_anchors != 1):
        parser.error("Multiple refresh anchors require teacher-forced warmup")
    if min(args.warmup_steps, args.joint_steps) < 0 or args.warmup_steps + args.joint_steps < 1:
        parser.error("Select at least one optimizer step")
    if min(args.accumulation, args.max_new_tokens, args.save_every, args.lr, args.clip, args.temperature) <= 0:
        parser.error("Accumulation, output cap, cadence, learning rate, clip and temperature must be positive")
    if args.stop_after_steps is not None and args.stop_after_steps < 1:
        parser.error("--stop-after-steps must be positive")
    if args.retain_selected_only and args.validation_rows is None:
        parser.error("Selected-only retention requires validation rows")
    if args.purpose == "study" and args.validation_rows is None:
        parser.error("Study checkpoint selection requires --validation-rows")
    if args.validation_prompts is not None and (not args.validation_rows or args.validation_prompts < 1):
        parser.error("--validation-prompts requires a positive count and --validation-rows")
    return args


@torch.no_grad()
def validate(model, teacher, rows, args, eos_ids, device, stop):
    """Evaluate the joint reached-row KL on fixed selection rows, anchors and RNG seeds."""
    indices = list(range(len(rows)))
    random.Random(args.seed).shuffle(indices)
    selected = indices if args.validation_prompts is None else indices[:args.validation_prompts]
    total_kl, score_rows, rounds, emitted = 0., 0, 0, 0
    model.eval()
    try:
        for i, idx in enumerate(selected):
            if stop[0]:
                return None
            row = rows[idx]
            digest = hashlib.sha256(f"{args.seed}/validation/{row['id']}".encode()).digest()
            seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
            cut = random.Random(seed).randrange(len(row["completion_ids"]))
            prompt = row["prompt_ids"] + row["completion_ids"][:cut]
            mode = args.decode if args.decode != "alternating" else ("greedy" if i % 2 == 0 else "stochastic")
            with torch.autocast(device.type, dtype=torch.bfloat16):
                sample = train_cycle(model, teacher, prompt, generator=torch.Generator(device=device).manual_seed(seed),
                                     eos=eos_ids, mode=mode, phase="joint", temperature=args.temperature,
                                     max_new_tokens=output_cap(prompt, args.max_new_tokens), joint_loss="reached")
            total_kl += float(sample.loss) * sample.loss_rows
            score_rows += sample.loss_rows
            rounds += len(sample.reached)
            emitted += len(sample.emitted)
    finally:
        model.train()
    return {"joint_reached_kl": total_kl / score_rows, "loss_rows": score_rows,
            "committed_tokens_per_round": emitted / rounds, "rounds": rounds,
            "turns": len(selected), "loss_coverage": "reached"}


def train(args, stop):
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("B training requires a CUDA device with BF16 support")
    device = torch.device("cuda", 0)
    if "H100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("This training protocol requires an allocated H100")
    snapshot = json.loads(args.teacher_snapshot.read_text())
    if snapshot["model_id"] != "Qwen/Qwen3-8B" or Path(snapshot["path"]).name != snapshot["revision"]:
        raise ValueError("Unexpected frozen target")
    rows = TrainingRows(args.rows, snapshot["revision"], args.seed)
    validation = (RegeneratedRows(args.validation_rows, split="validation_selection", revision=snapshot["revision"])
                  if args.validation_rows is not None else None)
    if validation is not None and not rows.groups.isdisjoint(validation.groups):
        raise ValueError("Train and validation share conversation groups")
    study_screen = checked_manifest(rows, validation) if args.purpose == "study" else None
    if study_screen:
        eligible = EligibleTrainingTurns(rows)
        rows.training_indices = eligible.indices
    cfg = ReserveConfig(states=args.states, mode=args.mode, full_head=args.full_head,
                        global_context=args.global_context)
    signature = {k: v for k, v in vars(args).items()
                 if k not in {"teacher_snapshot", "rows", "validation_rows", "run_dir", "resume", "save_every", "stop_after_steps", "profile_step",
                              "fork_from", "fork_sha256", "fork_source_change"}}
    signature.update(config=asdict(cfg), rows_sha256=rows.sha256, teacher_revision=snapshot["revision"],
                     validation_sha256=validation.sha256 if validation else None)
    sources = (Path(__file__), Path(__file__).with_name("reserve_b.py"),
               Path(__file__).with_name("reserve_rollout.py"), Path(__file__).with_name("reserve_teacher.py"),
               Path(__file__).with_name("training_measurements.py"),
               Path(__file__).with_name("candidate_retention.py"), Path(__file__).with_name("screened_inputs.py"),
               Path(__file__).with_name("training_eligibility.py"),
               Path(__file__).with_name("refresh_warmup.py"), Path(__file__).with_name("study_candidates.py"),
               Path(__file__).with_name("reserve_continuation.py"))
    from . import regenerated_rows
    signature.update(source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (*sources, Path(regenerated_rows.__file__))},
                     runtime={name: version(name) for name in ("torch", "transformers")},
                     stochastic_target="unfiltered finite-temperature softmax",
                     stochastic_proposal="unfiltered unit-temperature corrected softmax")
    if args.purpose == "study":
        signature["screened_export"] = study_screen
        signature["training_eligibility"] = eligible.receipt
        signature["rollout_validation_eligibility"] = "all screened selection turns including one-token answers"
    parent = None
    if args.fork_from:
        parent, provenance = inspect_parent(args.fork_from, args.fork_sha256, signature,
                                            args.fork_source_change, args.run_dir)
        signature["continuation"] = provenance
    parent_steps = signature.get("continuation", {}).get("parent_global_steps", 0)
    retention = CandidateRetention(args.run_dir, args.retain_selected_only)
    checkpoint = args.run_dir / "checkpoint.pt"
    metrics = args.run_dir / "metrics.jsonl"
    manifest = args.run_dir / "run-signature.json"
    encoded_signature = json.dumps(signature, sort_keys=True, indent=2) + "\n"
    if args.resume:
        if not manifest.exists() or manifest.read_text() != encoded_signature:
            raise ValueError("Resume requires an identical recorded training signature")
    else:
        if any(p.exists() for p in (metrics, manifest, checkpoint, args.run_dir / "initialization.pt",
                                    args.run_dir / "study-candidates.json", args.run_dir / "study-candidates")):
            raise ValueError("An existing run directory requires --resume")
        temp = manifest.with_suffix(".tmp")
        temp.write_text(encoded_signature)
        temp.replace(manifest)
    torch.manual_seed(args.seed)
    target = AutoModelForCausalLM.from_pretrained(
        snapshot["path"], torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=False).to(device)
    teacher = QwenBranchTeacher(target, cfg)
    eos_ids = target.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = target.config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    if args.purpose == "study" and not args.fork_from:
        initialization = args.run_dir / "initialization.pt"
        if not initialization.exists():
            # B initializes its trainable parameters on CPU. This small RNG snapshot
            # recreates the exact pre-update candidate for the fixed validation probe.
            atomic_checkpoint(initialization, {"kind": "cpu_rng_initialization", "step": 0,
                                              "signature": signature, "config": asdict(cfg),
                                              "torch_rng_state": torch.get_rng_state(),
                                              "dtype": str(torch.get_default_dtype())})
    model = ReserveB(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .95),
                            weight_decay=args.weight_decay, fused=True)
    completed = 0
    best = None
    pending = None
    study_data = None
    if args.resume and checkpoint.exists():
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if record["signature"] != signature:
            raise ValueError("Source, training schedule or model differs from the checkpoint")
        model.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        completed = record["completed_steps"]
        best = record["best_validation"]
        pending = record["pending_validation"]
        if args.purpose == "study":
            study_data = record["study_candidates"]
        del record
    elif args.fork_from:
        model.load_state_dict(parent["model"])
        opt.load_state_dict(parent["optimizer"])
        initialization = args.run_dir / "initialization.pt"
        if not initialization.exists():
            atomic_checkpoint(initialization, {"kind": "checkpoint_fork_initialization", "step": 0,
                                              "global_step": parent_steps, "signature": signature,
                                              "config": asdict(cfg), "parent": signature["continuation"],
                                              "model": model.state_dict()})
    del parent
    study = StudyCandidates(args.run_dir, signature, study_data) if args.purpose == "study" else None
    if args.resume:
        # Remove diagnostic records newer than the durable optimizer state after a crash.
        if metrics.exists():
            committed = []
            for line in metrics.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    break
                if item["step"] <= completed and (pending is None or item["step"] != completed):
                    committed.append(line)
            temp = metrics.with_suffix(".tmp")
            temp.write_text("".join(line + "\n" for line in committed))
            temp.replace(metrics)

    launch_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}/{time.time_ns()}"
    total_steps = args.warmup_steps + args.joint_steps
    if study is not None and pending is None:
        study.publish(completed, total_steps)
    print(json.dumps({"event": "ready", "parameters": sum(p.numel() for p in model.parameters()),
                      "train_rows": len(rows.training_indices), "completed": completed,
                      "global_completed_steps": parent_steps + completed, "joint_loss": args.joint_loss,
                      "target_revision": snapshot["revision"], "source_sha256": rows.sha256}), flush=True)
    def save(step, pending=None):
        atomic_checkpoint(checkpoint, {"format": 1, "signature": signature, "model": model.state_dict(),
                                      "optimizer": opt.state_dict(), "completed_steps": step, "best_validation": best,
                                      "global_completed_steps": parent_steps + step,
                                      "pending_validation": pending,
                                      "study_candidates": study.data if study is not None else None})
        if study is not None:
            sync_dir(args.run_dir)
            if pending is None:
                study.publish(step, total_steps)
        if args.retain_selected_only and pending is None:
            sync_dir(args.run_dir)
            retention.prune(args.run_dir / "best.json", step)
    def finish_record(record, evaluate):
        nonlocal best
        if evaluate:
            record["selection"] = validate(model, teacher, validation, args, eos_ids, device, stop)
            if record["selection"] is None:
                save(record["step"], pending=record)
                return False
            if study is not None:
                candidate = study.capture(record["step"],study.data["supervised_rows"],model,atomic_checkpoint)
                candidate["selection_diagnostics"] = record["selection"]
            else:
                candidate_name = f"candidate-step-{record['step']}.pt"
                retention.reserve(candidate_name)
                atomic_checkpoint(args.run_dir / candidate_name,
                                  {"model": model.state_dict(), "config": asdict(cfg), "signature": signature,
                                   "step": record["step"], "selection": record["selection"]})
                retention.validated(candidate_name, {"step": record["step"], "selection": record["selection"],
                                                     "seed": args.seed, "selection_sha256": validation.sha256})
                loss = record["selection"]["joint_reached_kl"]
                if best is None or loss < best["joint_reached_kl"]:
                    best = {"candidate": candidate_name, "step": record["step"], "joint_reached_kl": loss}
                    write_json(args.run_dir / "best.json", best)
        with metrics.open("a") as handle:
            print(json.dumps(record), file=handle, flush=True)
        print(json.dumps(record), flush=True)
        return True

    if pending is not None:
        if not finish_record(pending, True):
            return 75
        save(completed)
    elif args.fork_from and not args.resume:
        # Establish the transferred model and optimizer as this run's durable step zero.
        save(0)
    run_until = min(total_steps, args.stop_after_steps or total_steps)
    for step in range(completed, run_until):
        if stop[0]:
            save(step)
            print(json.dumps({"event": "interrupted", "completed_steps": step}), flush=True)
            return 75
        phase = "warmup" if step < args.warmup_steps else "joint"
        opt.zero_grad(set_to_none=True)
        numerator = 0.
        row_count = 0
        traces = []
        clock = StepClock(device, step + 1 in args.profile_step)
        work = Counter()
        for micro in range(args.accumulation):
            # A long accumulation window may exceed Slurm's warning time. Resume
            # its uncommitted microbatches deterministically from the last update.
            if stop[0]:
                clock.cancel()
                opt.zero_grad(set_to_none=True)
                save(step)
                print(json.dumps({"event": "interrupted", "completed_steps": step}), flush=True)
                return 75
            cursor = (training_cursor(signature, step, micro) if args.fork_from else
                      data_cursor(step,micro,args.accumulation,args.warmup_steps,args.joint_cursor_start_step))
            if phase == "warmup" and args.warmup_input == "teacher_forced":
                row = rows.row_for(cursor)
                refreshed = distill_turn(model, teacher, row, seed=args.seed, cursor=cursor,
                                         anchors=args.refresh_anchors, temperature=args.temperature,
                                         eos=eos_ids, stop=stop, autocast_dtype=torch.bfloat16,
                                         max_new_tokens=args.max_new_tokens)
                if refreshed is None:
                    clock.cancel()
                    opt.zero_grad(set_to_none=True)
                    save(step)
                    return 75
                summed_kl, observed, sampled = refreshed
                numerator += summed_kl
                row_count += observed["supervised_prediction_rows"]
                work.update(observed)
                traces.append({"id": row["id"], "warmup_input": "teacher_forced", "anchors": sampled,
                               "work": dict(observed)})
                continue
            prompt, row_id, preceding = rows.anchor(cursor)
            decode = args.decode if args.decode != "alternating" else ("greedy" if cursor % 2 == 0 else "stochastic")
            rng = torch.Generator(device=device).manual_seed(args.seed + cursor)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cycle = train_cycle(model, teacher, prompt, generator=rng, eos=eos_ids, mode=decode,
                                    phase=phase, max_new_tokens=output_cap(prompt, args.max_new_tokens),
                                    temperature=args.temperature, joint_loss=args.joint_loss)
            weighted = cycle.loss * cycle.loss_rows
            if not torch.isfinite(weighted):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}, row {row_id}")
            weighted.backward()
            numerator += float(weighted.detach())
            row_count += cycle.loss_rows
            work.update(cycle.work)
            work["assistant_input_tokens"] += preceding
            traces.append({"id": row_id, "preceding_assistant_tokens": preceding, "decode": decode,
                           "widths": cycle.widths, "accepted": cycle.accepted, "reached": cycle.reached,
                           "queries": cycle.queries, "emitted": len(cycle.emitted), "work": cycle.work})
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(row_count)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
        crossed = study.crossing(row_count) if study is not None else []
        pre_update_io = 0.
        if crossed:
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            study.capture(step,study.data["supervised_rows"],model,atomic_checkpoint)
            pre_update_io = time.perf_counter() - started
        opt.step()
        timing = clock.finish()
        timing["training_step_wall_seconds"] -= pre_update_io
        if study is not None:
            if crossed:
                study.capture(step+1,study.data["supervised_rows"] + row_count,model,atomic_checkpoint)
            study.advance(step,row_count,crossed)
        record = {"step": step + 1, "phase": phase, "kl": numerator / row_count, "loss_rows": row_count,
                  "global_step": parent_steps + step + 1,
                  "loss_coverage": ("teacher_forced" if args.warmup_input == "teacher_forced" else "all_proposed")
                                   if phase == "warmup" else args.joint_loss,
                  "data_cursor_start": (training_cursor(signature, step, 0) if args.fork_from else
                                        data_cursor(step,0,args.accumulation,args.warmup_steps,args.joint_cursor_start_step)),
                  "traces": traces, "grad_norm": float(norm), "elapsed_seconds": timing["training_step_wall_seconds"],
                  "training_work": dict(work), "gpu_training_timing": [timing],
                  "peak_device_bytes": torch.cuda.max_memory_allocated()}
        if study is not None:
            record.update(supervised_rows=study.data["supervised_rows"], crossed_row_milestones=crossed,
                          pre_update_candidate_io_seconds=pre_update_io)
        # Preserve completed execution attempts even when the last durable optimizer
        # checkpoint requires this update to be replayed after a crash.
        with (args.run_dir / "optimizer-work.jsonl").open("a") as audit:
            print(json.dumps({"step": step + 1, "launch_id": launch_id, "phase": phase,
                              "global_step": parent_steps + step + 1,
                              "loss_coverage": record["loss_coverage"], "data_cursor_start": record["data_cursor_start"],
                              "training_work": dict(work), "gpu_training_timing": [timing]}),
                  file=audit, flush=True)
        old_epoch = step * args.accumulation // len(rows.training_indices)
        new_epoch = (step + 1) * args.accumulation // len(rows.training_indices)
        candidate_due = step + 1 == total_steps or step + 1 in args.checkpoint_step
        if not args.fork_from:
            candidate_due |= new_epoch > old_epoch or step + 1 == args.warmup_steps
        if study is not None and step == args.warmup_steps and not args.fork_from:
            candidate_due = True
        if not finish_record(record, validation is not None and candidate_due):
            return 75
        if (step + 1) % args.save_every == 0 or candidate_due or crossed or step + 1 == run_until or stop[0]:
            save(step + 1)
        if stop[0] and step + 1 < total_steps:
            print(json.dumps({"event": "interrupted", "completed_steps": step + 1}), flush=True)
            return 75
    rows.close()
    if validation is not None:
        validation.close()
    print(json.dumps({"event": "complete" if max(completed, run_until) == total_steps else "step_limit",
                      "completed_steps": max(completed, run_until), "scheduled": total_steps}), flush=True)
    return 0


def main():
    args = arguments()
    stop = [False]
    def interrupt(signum, frame):
        stop[0] = True
    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with exclusive_run(args.run_dir):
        return train(args, stop)


if __name__ == "__main__":
    raise SystemExit(main())
