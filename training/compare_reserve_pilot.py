"""Pair observed selection cycles and bootstrap differences across source-stratified groups."""
import argparse
import hashlib
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cycles(paths, labels):
    paired = {k: {} for k in labels}
    shared = None
    for path in paths:
        run_path = path.parent / "run.json"
        run = json.loads(run_path.read_text())
        summary = json.loads((path.parent / "summary.json").read_text())
        if summary["run_sha256"] != digest(run_path) or summary["cycles_sha256"] != digest(path):
            raise ValueError("Measurement records differ from the completed summary")
        identity = {k: run[k] for k in ("selection_sha256", "teacher_revision", "seed", "requested_turns", "repetitions",
                                        "warmup_turns_per_candidate_repeat", "comparison", "timing", "torch",
                                        "gpu_model", "cuda_runtime", "transformers", "evaluation_source_sha256")}
        identity["weights"] = {k: run["checkpoint_sha256"][k] for k in labels}
        identity["protocol"] = summary["protocol"]
        identity["curricula"] = {k: summary["curricula"][k] for k in labels}
        identity["row_match"] = run.get("row_match")
        identity["exposure"] = {k:summary.get("exposure",{}).get(k) for k in labels}
        if shared is not None and identity != shared:
            raise ValueError("Selection data, model, training or timing identity differs between measurements")
        shared = identity
        observed = {k: Counter() for k in labels}
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                arm = row["candidate"]
                if arm not in paired:
                    continue
                key = (row["mode"], row["id"], row["cut"], row["seed"], row["repeat"])
                if row["mode"] != run["mode"] or not 0 <= row["repeat"] < run["repetitions"]:
                    raise ValueError("Raw cycle lies outside the completed measurement configuration")
                observed[arm][row["repeat"]] += 1
                if key in paired[arm] or not row.get("source"):
                    raise ValueError("Duplicated paired cycle or missing source")
                accepted = row["accepted"]
                if not 1 <= len(accepted) <= 4 or any(type(a) != int or not 0 <= a <= 7 for a in accepted):
                    raise ValueError("A cycle must contain one to four valid phase acceptance counts")
                recurrent = (accepted[1:] + [0,0,0])[:3]
                paired[arm][key] = (row["group_id"], row["source"], accepted[0],
                                    row["work"]["emitted_tokens"], row["cycle_seconds"], *recurrent, len(accepted))
        for label in labels:
            counts = [observed[label][i] for i in range(run["repetitions"])]
            if (counts != [run["requested_turns"]] * run["repetitions"]
                    or sum(counts) != summary["candidates"][label]["cycles"]):
                raise ValueError("The completed measurement lacks expected paired turns or timing repeats")
    keys = set(paired[labels[0]])
    if not keys or keys != set(paired[labels[1]]):
        raise ValueError("Candidates require matching nonempty turn, cut, seed, mode and repeat records")
    groups = {}
    for key in sorted(keys):
        a, b = [paired[label][key] for label in labels]
        if a[:2] != b[:2] or min(a[4], b[4]) <= 0:
            raise ValueError("Paired group, source or duration differs from its expected domain")
        g = groups.setdefault(a[0], {"sources": Counter(), "sums": [0.] * 15})
        g["sources"][a[1]] += 1
        values = (1, *a[2:5], *b[2:5], *a[5:], *b[5:])
        for i, v in enumerate(values):
            g["sums"][i] += v
    return groups


def contrast(sums):
    n, accept_a, tokens_a, sec_a, accept_b, tokens_b, sec_b = sums[:7]
    phase_a, rounds_a, phase_b, rounds_b = sums[7:10],sums[10],sums[11:14],sums[14]
    phase_deltas = [(b-a)/n for a,b in zip(phase_a,phase_b)]
    total_a, total_b = accept_a + sum(phase_a), accept_b + sum(phase_b)
    return ((accept_b - accept_a) / n, (tokens_b / sec_b) / (tokens_a / sec_a) - 1.,
            *phase_deltas, sum(phase_deltas), (total_b-total_a)/n,
            total_b/rounds_b-total_a/rounds_a, tokens_b/rounds_b-tokens_a/rounds_a)


METRICS = ("first_round_accepted_difference", "committed_throughput_relative_difference",
           "r1_accepted_per_original_cycle_difference", "r2_accepted_per_original_cycle_difference",
           "r3_accepted_per_original_cycle_difference", "recurrent_accepted_per_original_cycle_difference",
           "whole_cycle_accepted_per_original_cycle_difference", "accepted_per_verification_round_difference",
           "committed_per_verification_round_difference")


def estimate(groups, replicates, seed):
    strata = defaultdict(list)
    total = [0.] * 15
    for name, group in sorted(groups.items()):
        # Give a cross-source family one deterministic resampling stratum.
        primary = min(group["sources"], key=lambda s: (-group["sources"][s], s))
        strata[primary].append(group["sums"])
        for i, val in enumerate(group["sums"]):
            total[i] += val
    point = contrast(total)
    rng = random.Random(seed)
    sims = [[] for _ in METRICS]
    for _ in range(replicates):
        sample = [0.] * 15
        for values in strata.values():
            for row in rng.choices(values, k=len(values)):
                for i, val in enumerate(row):
                    sample[i] += val
        for axis, value in enumerate(contrast(sample)):
            sims[axis].append(value)
    summary = {}
    for axis, key in enumerate(METRICS):
        vals = sorted(sims[axis])
        summary[key] = {"point": point[axis], "ci95": [vals[int((replicates-1)*.025)], vals[int((replicates-1)*.975)]]}
    return {"paired_cycles": int(total[0]), "groups": len(groups), "stratum_groups": {k:len(v) for k,v in strata.items()},
            "replicates": replicates, "seed": seed, **summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cycles", type=Path, action="append", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--replicates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.reference == args.candidate or args.replicates < 2:
        p.error("Supply distinct candidate labels and at least two bootstrap replicates")
    groups = collect_cycles(args.cycles, [args.reference, args.candidate])
    print(json.dumps({"reference": args.reference, "candidate": args.candidate,
                      **estimate(groups, args.replicates, args.seed)}, indent=2))


if __name__ == "__main__":
    main()
