"""Map the measured batch and immutable training turns to pilot or study step counts."""
import argparse
import json
from pathlib import Path
from .regenerated_rows import RegeneratedRows


def plan(turns, global_batch, passes, warmup_passes):
    if not (turns >= global_batch >= 1 and 0 < warmup_passes < passes):
        raise ValueError("Require a full batch and at least one warmup and joint pass")
    steps = turns // global_batch
    total = steps * passes
    return {"global_batch_turns": global_batch, "microbatch_turns": 1, "nominal_passes": passes,
            "native_steps_per_epoch": steps, "optimizer_steps_each_method": total,
            "turn_exposures_each_method": total * global_batch,
            "native_omitted_per_shuffled_epoch": turns % global_batch, "b_anchors_per_turn_exposure": 1,
            "b_warmup_steps": warmup_passes * steps, "b_joint_steps": (passes - warmup_passes) * steps,
            "b_max_supervised_rows_per_warmup_anchor": 7, "b_max_supervised_rows_per_joint_anchor": 28,
            "b_completed_row_sweeps": (total * global_batch) // turns,
            "b_remaining_turns_in_partial_sweep": (total * global_batch) % turns}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--passes", type=int, required=True)
    p.add_argument("--warmup-passes", type=int, required=True)
    args = p.parse_args()
    snapshot = json.loads(args.teacher_snapshot.read_text())
    rows = RegeneratedRows(args.rows, split="train", revision=snapshot["revision"])
    try:
        result = plan(len(rows), args.global_batch, args.passes, args.warmup_passes)
        result.update(dataset_sha256=rows.sha256, teacher_revision=rows.revision, turns=len(rows),
                      conversations=rows.conversation_count, corpus_current_assistant_tokens=rows.completion_tokens,
                      corpus_prefix_tokens=rows.prompt_tokens, one_token_completions=rows.short_completions)
        print(json.dumps(result, indent=2))
    finally:
        rows.close()


if __name__ == "__main__":
    main()
