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
import math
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
from .refresh_warmup import distill_turn, promotion_example, promotion_loss
from .reserve_teacher import QwenBranchTeacher
from .training_measurements import StepClock
from .candidate_retention import CandidateRetention, sync_dir, write_json
from .screened_inputs import checked_manifest
from .study_candidates import StudyCandidates, required_selection_steps
from .reserve_continuation import inspect_parent, optimizer_parameters, restore_parent, training_cursor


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
    parser.add_argument("--curriculum", choices=["legacy", "mixed_a", "mixed_b"], default="legacy")
    parser.add_argument("--warmup-input", choices=["proposals", "teacher_forced"])
    parser.add_argument("--refresh-anchors", type=int)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--joint-steps", type=int, required=True)
    parser.add_argument("--joint-loss", choices=["reached", "all_proposed"])
    parser.add_argument("--joint-cursor-start-step",type=int,help="Register the first data step used by the joint phase")
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--residual-lr", type=float, help="Separate AdamW learning rate for the added prefix residual")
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
    parser.add_argument("--prefix-residual", choices=["none", "conditioned", "anchor_control"])
    parser.add_argument("--prefix-residual-width", type=int, default=128)
    parser.add_argument("--head-only-steps", type=int, default=0,
                        help="Train only the new prefix residual on clean teacher-forced windows for N local updates")
    parser.add_argument("--promotion-weight", type=float, default=0.,
                        help="Weight of the separately averaged clean reserve-promotion KL during full joint updates")
    parser.add_argument("--evaluate-promotion", action="store_true",
                        help="Measure fixed clean reserve-promotion examples alongside reached validation")
    parser.add_argument("--validation-clean-anchors", type=int, default=1)
    parser.add_argument("--global-context", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fork-from", type=Path, help="Completed parent model and optimizer checkpoint")
    parser.add_argument("--fork-sha256", help="Expected SHA-256 of the immutable parent checkpoint")
    parser.add_argument("--fork-source-change", action="append", default=[],
                        help="Reviewed source filename changed or added since the parent; repeat for each")
    args = parser.parse_args()
    mixed = args.curriculum != "legacy"
    defaults = {"warmup_input": "teacher_forced" if mixed else "proposals",
                "refresh_anchors": 8 if mixed else 1, "joint_loss": "all_proposed" if mixed else "reached",
                "accumulation": 64 if mixed else 1, "lr": 3e-4 if mixed else 5e-5,
                "prefix_residual": "conditioned" if mixed else "none"}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if mixed and (args.warmup_steps or args.head_only_steps or args.promotion_weight or
                  args.warmup_input != "teacher_forced" or args.joint_loss != "all_proposed"
                  or args.decode != "alternating" or args.accumulation != 64):
        parser.error("Mixed training requires 64 turns, clean teacher forcing and alternating all-proposed rollouts")
    if mixed and args.curriculum == "mixed_b" and not args.fork_from:
        parser.error("Mixed stage B requires the saved model and optimizer from mixed training")
    if args.prefix_residual_width < 1 or args.full_head and args.prefix_residual != "none":
        parser.error("Prefix residuals need positive width and the base shortlist head")
    if args.residual_lr is not None and (mixed or not args.fork_from or args.prefix_residual == "none"
                                        or not math.isfinite(args.residual_lr) or args.residual_lr <= 0):
        parser.error("--residual-lr requires a positive rate and a forked conditional or control head")
    if not 0 <= args.head_only_steps <= args.joint_steps:
        parser.error("--head-only-steps must fit inside the local joint schedule")
    if args.head_only_steps and (args.prefix_residual == "none" or not args.fork_from
                                 or args.warmup_input != "teacher_forced" or args.warmup_steps):
        parser.error("Head-only adaptation requires a prefix residual, parent fork, teacher-forced input and zero warmup")
    if not math.isfinite(args.promotion_weight) or args.promotion_weight < 0:
        parser.error("--promotion-weight must be finite and nonnegative")
    if args.promotion_weight and args.mode == "always_refresh":
        parser.error("Clean reserve promotion requires a recurrent transition")
    if not 1 <= args.validation_clean_anchors <= 8:
        parser.error("Choose between one and eight fixed clean validation anchors per turn")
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
    promotion_kl, promotion_rows, promotion_turns = 0., 0, 0
    promotion_counts, promotion_matches = Counter(), Counter()
    measure_promotion = (getattr(args, "promotion_weight", 0.) or getattr(args, "evaluate_promotion", False)
                         or getattr(args, "curriculum", "legacy") != "legacy")
    measure_slots = measure_promotion or getattr(args, "prefix_residual", "none") != "none"
    clean_slots, rollout_slots = {}, {}
    if measure_slots:
        from .reserve_curriculum import fixed_clean_metrics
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
                                     max_new_tokens=output_cap(prompt, args.max_new_tokens), joint_loss="reached",
                                     collect_slots=bool(measure_slots))
                if measure_slots:
                    for slot, counters in sample.by_slot.items():
                        rollout_slots.setdefault(mode, {}).setdefault(slot, Counter()).update(counters)
                    example = (promotion_example(row, model.c, seed, idx, eos_ids, args.max_new_tokens, sample=False)
                               if measure_promotion else None)
                    clean, promoted = fixed_clean_metrics(model, teacher, row, seed=seed, cursor=idx,
                        anchors=args.validation_clean_anchors, temperature=args.temperature, eos=eos_ids,
                        max_new_tokens=args.max_new_tokens, promotion=example)
                    for slot, counters in clean.items():
                        clean_slots.setdefault(slot, Counter()).update(counters)
                    if promoted is not None:
                        extra, matches = promoted
                        promotion_turns += 1
                        promotion_kl += float(extra)
                        promotion_rows += len(matches)
                        for slot, match in enumerate(matches.tolist(), 1):
                            promotion_counts[slot] += 1
                            promotion_matches[slot] += int(match)
            total_kl += float(sample.loss) * sample.loss_rows
            score_rows += sample.loss_rows
            rounds += len(sample.reached)
            emitted += len(sample.emitted)
    finally:
        model.train()
    result = {"joint_reached_kl": total_kl / score_rows, "loss_rows": score_rows,
              "committed_tokens_per_round": emitted / rounds, "rounds": rounds,
              "turns": len(selected), "loss_coverage": "reached"}
    if measure_promotion:
        result["clean_promotion"] = {"mean_kl": promotion_kl / promotion_rows if promotion_rows else None,
                                     "eligible_turns": promotion_turns, "rows": promotion_rows,
                                     "counts_by_slot": dict(promotion_counts),
                                     "matches_by_slot": dict(promotion_matches)}
    if measure_slots:
        result["fixed_clean_by_slot"] = {slot: {**stats, "mean_kl": stats["kl_sum"] / stats["count"]}
                                         for slot, stats in clean_slots.items()}
        result["rollout_by_decode_and_slot"] = {
            mode: {slot: dict(stats) for slot, stats in slots.items()} for mode, slots in rollout_slots.items()}
    return result


def require_training_device():
    """Validate the allocated GPU before loading the target or creating weights."""
    expected = os.environ.get("HPML_EXPECTED_GPU", "H100")
    allowed = {"H100", "NVIDIA RTX A6000", "NVIDIA L40", "NVIDIA L40S"}
    if expected not in allowed:
        raise RuntimeError(f"Unsupported training GPU selection: {expected}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA device with BF16 support")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires exactly one allocated GPU")
    device = torch.device("cuda", 0)
    actual = torch.cuda.get_device_name(device)
    matches = "H100" in actual if expected == "H100" else actual == expected
    if not matches:
        raise RuntimeError(f"Training requires {expected}; allocated device is {actual}")
    return device


def train(args, stop):
    from transformers import AutoModelForCausalLM

    device = require_training_device()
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
                        global_context=args.global_context, prefix_residual=args.prefix_residual,
                        prefix_residual_width=args.prefix_residual_width)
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
    mixed = args.curriculum != "legacy"
    if mixed:
        from .reserve_curriculum import mixed_update
        signature["lr_schedule"] = {"linear_warmup_global_updates": 16, "constant_after_warmup": args.lr}
    if mixed or args.prefix_residual != "none" or args.evaluate_promotion or args.promotion_weight:
        sources += (Path(__file__).with_name("reserve_curriculum.py"),)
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
    opt = torch.optim.AdamW(optimizer_parameters(model, args.residual_lr), lr=args.lr, betas=(.9, .95),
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
        restore_parent(model, opt, parent, signature["continuation"].get("added_prefix_residual", False))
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
    validation_steps = set(args.checkpoint_step) | {total_steps}
    if study is not None:
        validation_steps.update(required_selection_steps(signature))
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
        head_only = step < args.head_only_steps
        if args.head_only_steps and step in {completed, args.head_only_steps}:
            model.requires_grad_(not head_only)
            model.head.prefix_residual.requires_grad_(True)
        phase = "head_only" if head_only else ("warmup" if step < args.warmup_steps else "joint")
        opt.zero_grad(set_to_none=True)
        numerator = 0.
        row_count = 0
        traces = []
        promotions = []
        clock = StepClock(device, step + 1 in args.profile_step)
        work = Counter()
        microbatches = range(args.accumulation)
        if mixed:
            phase = args.curriculum
            for group in opt.param_groups:
                group["lr"] = args.lr * min((parent_steps + step + 1) / 16, 1.)
            first_cursor = training_cursor(signature, step, 0) if args.fork_from else step * args.accumulation
            result = mixed_update(model, teacher, rows, range(first_cursor, first_cursor + args.accumulation),
                                  stage=phase, seed=args.seed, eos=eos_ids, temperature=args.temperature,
                                  max_new_tokens=args.max_new_tokens, stop=stop, refresh_anchors=args.refresh_anchors,
                                  autocast_dtype=torch.bfloat16)
            if result is None:
                clock.cancel()
                opt.zero_grad(set_to_none=True)
                save(step)
                return 75
            objective, row_count, work, traces, terms = result
            numerator = objective * row_count
            microbatches = ()
        for micro in microbatches:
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
            if phase in {"head_only", "warmup"} and args.warmup_input == "teacher_forced":
                row = rows.row_for(cursor)
                refreshed = distill_turn(model, teacher, row, seed=args.seed, cursor=cursor,
                                         anchors=args.refresh_anchors, temperature=args.temperature,
                                         eos=eos_ids, stop=stop, autocast_dtype=torch.bfloat16,
                                         max_new_tokens=args.max_new_tokens, head_only=head_only)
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
            if args.promotion_weight and phase == "joint":
                example = promotion_example(rows.row_for(cursor), model.c, args.seed, cursor,
                                            eos_ids, args.max_new_tokens)
                if example is not None:
                    promotions.append(example)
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
        if row_count == 0:
            raise ValueError("The effective batch has no supervised prediction rows")
        if not mixed:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(row_count)
        promotion_rows = sum(example[3] for example in promotions)
        promotion_kl = 0.
        promotion_jumps = Counter()
        promotion_positions = Counter()
        for example in promotions:
            if stop[0]:
                clock.cancel()
                opt.zero_grad(set_to_none=True)
                save(step)
                return 75
            with torch.autocast("cuda", dtype=torch.bfloat16):
                extra, _ = promotion_loss(model, teacher, example, args.temperature)
            (extra * (args.promotion_weight / promotion_rows)).backward()
            promotion_kl += float(extra.detach())
            _, _, jump, width = example
            promotion_jumps[jump] += 1
            if model.c.mode != "matched_fresh":
                promotion_positions.update(range(jump + 1, min(model.c.states, jump + width) + 1))
            work.update(turn_exposures_promotion=1, teacher_backbone_calls=1, teacher_token_rows=len(example[0]),
                        anchors=2, state_queries=2 * model.c.states, refresh_rounds=1, update_rounds=1,
                        teacher_logit_rows=width, clean_promotion_rows=width, supervised_prediction_rows=width,
                        base_draft_logit_rows=0 if model.c.full_head else width,
                        shortlist_correction_rows=0 if model.c.full_head else width,
                        full_correction_vocab_rows=width if model.c.full_head else 0,
                        prefix_residual_vocab_rows=max(width - 1, 0) if model.c.prefix_residual != "none" else 0)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
        scored_rows = row_count + promotion_rows
        crossed = study.crossing(scored_rows) if study is not None else []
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
                study.capture(step+1,study.data["supervised_rows"] + scored_rows,model,atomic_checkpoint)
            study.advance(step,scored_rows,crossed)
        record = {"step": step + 1, "phase": phase, "kl": numerator / row_count, "loss_rows": row_count,
                  "global_step": parent_steps + step + 1,
                  "loss_coverage": ("teacher_forced" if args.warmup_input == "teacher_forced" else "all_proposed")
                                   if phase in {"head_only", "warmup"} else args.joint_loss,
                  "data_cursor_start": (training_cursor(signature, step, 0) if args.fork_from else
                                        data_cursor(step,0,args.accumulation,args.warmup_steps,args.joint_cursor_start_step)),
                  "traces": traces, "grad_norm": float(norm), "elapsed_seconds": timing["training_step_wall_seconds"],
                  "training_work": dict(work), "gpu_training_timing": [timing],
                  "peak_device_bytes": torch.cuda.max_memory_allocated()}
        if args.promotion_weight:
            record["promotion"] = {"primary_rows": row_count, "rows": promotion_rows,
                                   "mean_kl": promotion_kl / promotion_rows if promotion_rows else None,
                                   "weight": args.promotion_weight, "jump_counts": dict(promotion_jumps),
                                   "old_slots_one_based": dict(promotion_positions)}
            record["training_objective"] = record["kl"] + (args.promotion_weight * promotion_kl / promotion_rows
                                                           if promotion_rows else 0.)
        if mixed:
            record.update(loss_coverage=phase, mixed_objective=objective, objective_terms=terms,
                          learning_rate=opt.param_groups[0]["lr"])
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
        candidate_due = step + 1 in validation_steps
        if not args.fork_from and not mixed:
            old_epoch = step * args.accumulation // len(rows.training_indices)
            new_epoch = (step + 1) * args.accumulation // len(rows.training_indices)
            candidate_due |= new_epoch > old_epoch or step + 1 == args.warmup_steps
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
