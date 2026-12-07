"""Count real model work and distinguish training time from Slurm allocation time."""
from collections import Counter
import os
import socket
import time

import torch


def native_counts(method, batch, result, depth=None):
    mask = batch["loss_mask"]
    rows = mask.numel()
    if method == "peagle":
        by_depth = [result[f"position_{i}_acc_total"].detach().long() for i in range(depth)]
        # COD includes the complete shifted context at depth zero, then valid samples.
        projected = rows + sum(by_depth[1:])
        return {"supervised_prediction_rows": sum(by_depth), "base_draft_logit_rows": projected,
                "teacher_logit_rows": rows}
    if method == "eagle3":
        # The trainer supplies unpadded rows. The native TTT loss clears the last
        # position, then shifts its mask one place left at each successive depth.
        valid = sum(mask[:, i:-1].sum() for i in range(depth))
        return {"supervised_prediction_rows": valid, "base_draft_logit_rows": rows * depth,
                "teacher_logit_rows": rows}
    return {"draft_markov_vocab_rows": result.eval_mask.numel() if method == "dspark" else 0,
            "configured_anchor_slots": result.block_keep_mask.numel(),
            "eligible_anchors": (mask[:, :-1].bool() & mask[:, 1:].bool()).sum(),
            "active_anchors": result.block_keep_mask.sum(),
            "supervised_prediction_rows": result.eval_mask.sum(),
            "base_draft_logit_rows": result.eval_mask.numel(), "teacher_logit_rows": result.eval_mask.numel()}


def reserve_round(cfg, phase, width, projection_width, prior_bank, displacement, bank, outcome):
    refreshing = phase == 0 or cfg.mode == "always_refresh"
    reused = not refreshing and cfg.mode != "matched_fresh"
    overlap = max(0, min(bank, prior_bank - displacement)) if reused else 0
    promoted = (max(0, min(prior_bank, displacement + min(cfg.active, bank)) -
                    max(displacement, cfg.active)) if reused else 0)
    return Counter(refresh_rounds=int(refreshing), update_rounds=int(not refreshing),
                   state_queries=bank, previous_states_aligned=overlap,
                   previous_reserve_states_entering_active=promoted,
                   verification_rounds=1, teacher_backbone_calls=1, teacher_token_rows=width + 1,
                   teacher_logit_rows=width + 1, base_draft_logit_rows=0 if cfg.full_head else projection_width,
                   full_correction_vocab_rows=width if cfg.full_head else 0,
                   prefix_residual_vocab_rows=max(width - 1, 0) if getattr(cfg, "prefix_residual", "none") != "none" else 0,
                   shortlist_correction_rows=0 if cfg.full_head else width,
                   proposed_tokens=width, reached_proposals=outcome.reached,
                   accepted_proposals=outcome.accepted, corrections=int(outcome.rejected),
                   bonuses=len(outcome.emitted) - outcome.accepted - int(outcome.rejected),
                   unexamined_proposals=width - outcome.reached, emitted_tokens=len(outcome.emitted))


def global_counts(counts, device, dist):
    keys = sorted(counts)
    packed = torch.stack([torch.as_tensor(counts[key], dtype=torch.long, device=device) for key in keys])
    dist.all_reduce(packed)
    return dict(zip(keys, packed.cpu().tolist()))


def union_duration(intervals):
    total, end = 0., float("-inf")
    for left, right in sorted(intervals):
        total += max(0., right - max(left, end))
        end = max(end, right)
    return total


class StepClock:
    """Wall time per rank; optional Kineto tracing separates active CUDA kernels."""
    def __init__(self, device, profile):
        self.device = device
        torch.cuda.synchronize(self.device)
        self.profiler = None
        if profile:
            self.profiler = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.profiler.start()
        self.start = time.perf_counter()

    def finish(self):
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - self.start
        result = {"rank": int(os.environ.get("RANK", "0")), "node": socket.gethostname(),
                  "cuda_device": self.device.index, "job_id": os.environ.get("SLURM_JOB_ID"),
                  "training_step_wall_seconds": elapsed, "kernel_busy_seconds": None,
                  "scope": "forward/backward/optimizer and in-step collectives, excluding validation/checkpoints"}
        if self.profiler is not None:
            self.profiler.stop()
            intervals = [(e.time_range.start, e.time_range.end) for e in self.profiler.events()
                         if e.device_type == torch.autograd.DeviceType.CUDA and e.device_index == self.device.index
                         and not e.name.lower().startswith(("memcpy", "memset", "[memory]"))]
            if not intervals:
                raise RuntimeError("The requested CUDA profile contained no kernel intervals")
            result["kernel_busy_seconds"] = union_duration(intervals) * 1e-6
        return result

    def cancel(self):
        if self.profiler is not None:
            self.profiler.stop()
