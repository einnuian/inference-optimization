"""Map the measured batch and immutable training turns to pilot or study step counts."""
import argparse
import json
from pathlib import Path
from .regenerated_rows import RegeneratedRows
from .training_eligibility import EligibleTrainingTurns


def plan(turns, global_batch, passes, warmup_passes, *, refresh_anchors=1, warmup_input="teacher_forced"):
    if not (turns >= global_batch >= 1 and 0 < warmup_passes < passes):
        raise ValueError("Require a full batch and at least one warmup and joint pass")
    if refresh_anchors < 1 or warmup_input not in {"teacher_forced", "proposals"}:
        raise ValueError("Register a positive refresh anchor cap and a supported warmup input")
    if warmup_input == "proposals" and refresh_anchors != 1:
        raise ValueError("Proposal warmup uses one anchor per turn")
    steps = turns // global_batch
    total = steps * passes
    return {"global_batch_turns": global_batch, "microbatch_turns": 1, "nominal_passes": passes,
            "native_steps_per_epoch": steps, "optimizer_steps_each_method": total,
            "turn_exposures_each_method": total * global_batch,
            "native_omitted_per_shuffled_epoch": turns % global_batch,
            "b_warmup_input": warmup_input, "b_refresh_anchor_cap_per_turn": refresh_anchors,
            "b_joint_anchors_per_turn_exposure": 1,
            "b_warmup_steps": warmup_passes * steps, "b_joint_steps": (passes - warmup_passes) * steps,
            "b_max_supervised_rows_per_warmup_anchor": 7,
            "b_max_supervised_rows_per_warmup_turn": 7 * refresh_anchors,
            "b_max_supervised_rows_per_joint_anchor": 28,
            "exposure_interpretation": "Anchor caps and row maxima are planning bounds. Training receipts record actual supervision after answer-length and stopping limits.",
            "b_completed_row_sweeps": (total * global_batch) // turns,
            "b_remaining_turns_in_partial_sweep": (total * global_batch) % turns}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--passes", type=int, required=True)
    p.add_argument("--warmup-passes", type=int, required=True)
    p.add_argument("--refresh-anchors", type=int, required=True)
    p.add_argument("--warmup-input", choices=("teacher_forced", "proposals"), default="teacher_forced")
    args = p.parse_args()
    snapshot = json.loads(args.teacher_snapshot.read_text())
    rows = RegeneratedRows(args.rows, split="train", revision=snapshot["revision"])
    try:
        eligible = EligibleTrainingTurns(rows)
        result = plan(len(eligible), args.global_batch, args.passes, args.warmup_passes,
                      refresh_anchors=args.refresh_anchors, warmup_input=args.warmup_input)
        result.update(dataset_sha256=rows.sha256, teacher_revision=rows.revision, turns=len(eligible),
                      training_eligibility=eligible.receipt,
                      source_conversations=rows.conversation_count, conversations=eligible.receipt["eligible_conversations"], corpus_current_assistant_tokens=rows.completion_tokens,
                      corpus_prefix_tokens=rows.prompt_tokens, one_token_completions=rows.short_completions)
        print(json.dumps(result, indent=2))
    finally:
        rows.close()


if __name__ == "__main__":
    main()
