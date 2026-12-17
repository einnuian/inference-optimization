"""Compute masked-block exposure from actual answer lengths before training."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .regenerated_rows import RegeneratedRows


def truncated_block_sum(remaining, width):
    short = min(remaining, width - 1)
    return short * (short + 1) // 2 + max(0, remaining - short) * width


def expected_positions(available, anchors, width):
    if available < 0 or anchors < 1 or width < 1:
        raise ValueError("Invalid eligible positions, anchor cap or block width")
    count = min(available, anchors)
    return count, (count * truncated_block_sum(available, width) / available if available else 0.)


def exposure(lengths, caps, width=7):
    native_count = 0
    expected_native = 0.
    teacher_forced = {a: [0, 0.] for a in caps}
    joint_anchors = {a: 0 for a in caps}
    for length, turns in lengths.items():
        n, rows = expected_positions(length - 1, 512, width)
        native_count += n * turns
        expected_native += rows * turns
        for cap in caps:
            # B can cut before the first assistant token and train that first answer token.
            n, rows = expected_positions(length, cap, width)
            teacher_forced[cap][0] += n * turns
            teacher_forced[cap][1] += rows * turns
            joint_anchors[cap] += n * turns
    return {"native_ds_active_anchors": native_count, "native_ds_expected_scored_rows": expected_native,
            "teacher_forced_refresh_by_cap": {k: {"anchors": v[0], "expected_rows": v[1]}
                                              for k, v in teacher_forced.items()},
            "joint_by_cap": {k: {"anchors": n, "max_scored_rows_before_eos_or_context_caps": n * 4 * width}
                              for k, n in joint_anchors.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--caps", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    args = p.parse_args()
    rev = json.loads(args.teacher_snapshot.read_text())["revision"]
    rows = RegeneratedRows(args.rows, split="train", revision=rev)
    try:
        lengths = Counter(len(rows[i]["completion_ids"]) for i in range(len(rows)))
        print(json.dumps({"sha256": rows.sha256, "turns": len(rows), **exposure(lengths, args.caps)},
                         indent=2))
    finally:
        rows.close()


if __name__ == "__main__":
    main()
