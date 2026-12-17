"""Locate comparable supervised-row and teacher-row milestones in completed update records."""
import argparse
from collections import Counter
import json
from pathlib import Path


def collect(path, through):
    records = {}
    attempts = 0
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            record = json.loads(line)
            if record["step"] <= through:
                records[record["step"]] = record
                attempts += 1
    if sorted(records) != list(range(1, through + 1)):
        raise ValueError("Missing optimizer-step receipts through the requested checkpoint")
    return list(records[i] for i in range(1, through + 1)), attempts


def summarize(records, targets):
    cumulative = Counter()
    first = {}
    duration = 0.
    sampled_kernel_seconds = 0.
    profiled_updates = 0
    for record in records:
        cumulative.update(record["training_work"])
        timings = record["gpu_training_timing"]
        duration += sum(t["training_step_wall_seconds"] for t in timings)
        samples = [t["kernel_busy_seconds"] for t in timings if t["kernel_busy_seconds"] is not None]
        sampled_kernel_seconds += sum(samples)
        profiled_updates += bool(samples)
        for metric, target in targets.items():
            if metric not in first and cumulative[metric] >= target:
                first[metric] = {"first_step_at_or_above": record["step"], "observed": cumulative[metric],
                                 "overshoot": cumulative[metric] - target}
    turns = cumulative["turn_exposures"]
    return {"totals": dict(cumulative), "prediction_rows_per_turn": cumulative["supervised_prediction_rows"] / turns,
            "anchors_per_turn": cumulative["anchors"] / turns if "anchors" in cumulative else None,
            "active_block_anchors_per_turn": cumulative["active_anchors"] / turns if "active_anchors" in cumulative else None,
            "teacher_rows_per_turn": cumulative["teacher_token_rows"] / turns,
            "rank_summed_step_wall_seconds": duration, "sampled_kernel_busy_seconds": sampled_kernel_seconds,
            "profiled_updates": profiled_updates,
            "matched_milestones": {key: first.get(key) for key in targets}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                   help="Compare completed training runs on the same immutable corpus.")
    p.add_argument("--through", action="append", required=True, metavar="LABEL=COMPLETED_STEP",
                   help="Durable checkpoint update count for each run.")
    p.add_argument("--reference", required=True, help="Use these observed totals as independent sensitivity targets.")
    args = p.parse_args()
    runs = dict(item.split("=", 1) for item in args.run)
    steps = {k: int(v) for k, v in (s.split("=", 1) for s in args.through)}
    if set(runs) != set(steps) or len(runs) != len(args.run) or min(steps.values()) < 1 or args.reference not in runs:
        p.error("Specify a unique name and a positive completed checkpoint step for every run")
    records, attempts, data = {}, {}, set()
    for label, path in runs.items():
        root = Path(path)
        signature_path = root / "run.json" if (root / "run.json").exists() else root / "run-signature.json"
        signature = json.loads(signature_path.read_text())
        data.add((signature.get("train_sha256", signature.get("rows_sha256")), signature["teacher_revision"]))
        records[label], attempts[label] = collect(root / "optimizer-work.jsonl", steps[label])
    if len(data) != 1:
        raise ValueError("Exposure comparisons require common training bytes and frozen teacher")
    base = summarize(records[args.reference], {})["totals"]
    targets = {k: base[k] for k in ("supervised_prediction_rows", "teacher_token_rows")}
    print(json.dumps({"reference": args.reference, "targets": targets, "completed_update_attempts": attempts,
                      "through": steps, "runs": {k: summarize(v, targets) for k, v in records.items()}}, indent=2))


if __name__ == "__main__":
    main()
