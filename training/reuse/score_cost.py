"""Charge each Compact readout once per deployment of a single policy.

Elapsed times cover full requests on one GPU. The setup term covers the
additional matrix construction recorded by score_benchmark.prepare, including
one score buffer for CachedScores. The benchmark holds all policies in memory
at once. Its allocator peak cannot be attributed to any individual method.
"""
from __future__ import annotations

import argparse
import math
from fractions import Fraction
from pathlib import Path

from .artifacts import read
from .compact import Config
from .export_attempts import verified_results
from .native_panel import controlled_methods
from .paired import export
from .score_benchmark import FOLDED, NAMES, REUSE, validate


def storage(prompt, output, rounds, c=Config()):
    """Bound submitted bytes in the BF16 score buffer from retained trace counts.

    The trace preserves the sum of advances and hashes the individual steps.
    Both decoders skip the final update. Each step advances 1 to 8 positions.
    These counts describe logical tensor operands, independent of hardware caches.
    """
    if (any(type(k) is not int for k in (prompt, output, rounds))
            or min(output, prompt) < 1 or not 0 <= rounds <= output-1 <= rounds*(c.slots+1)
            or c.slots >= c.window):
        raise ValueError("Inconsistent prompt, answer length or number of draft rounds")
    row = 2*c.vocab
    w = min(prompt, c.window) if rounds else 0
    total = output-1
    lower = max(0, rounds-1, total-(c.slots+1))
    upper = min(max(total-1, 0), max(rounds-1, 0)*(c.slots+1))
    return dict(prompt_rows=w, reset_bytes=c.window*row if rounds else 0,
                prompt_copy_bytes=w*row, score_operand_bytes=rounds*c.window*row,
                update_bytes_low=lower*row, update_bytes_high=upper*row)


def boundary(setup, attempts, direct_seconds, new_seconds):
    """First integer request count that saves time under the observed mean durations."""
    if (type(attempts) is not int or attempts < 1 or min(direct_seconds, new_seconds, setup) <= 0
            or not all(map(math.isfinite, (direct_seconds, new_seconds, setup)))):
        raise ValueError("Invalid setup or measured durations")
    if direct_seconds <= new_seconds:
        return ""
    gain = Fraction(direct_seconds)-Fraction(new_seconds)
    return (Fraction(setup)*attempts)//gain+1


def costs(data, info, peak, totals, records):
    validate(info)
    labels = ["/".join(p) for p in controlled_methods("scores")]
    inputs = data["inputs"]
    if (data["profile"] != "scores" or data["workload"] != "gsm8k" or len(inputs) != data["count"]
            or [t["method"] for t in totals] != labels or set(records) != set(labels)
            or type(peak) is not int or peak < info["history_bytes"]+info["projection_bytes"]):
        raise ValueError("Expected a complete Compact projection study on one device")
    by_name = {r["method"]: r for r in totals}
    results = []
    for name, total in by_name.items():
        checkpoint, policy = name.split("/")
        attempts, elapsed = total["attempts"], total["seconds"]
        if (set(records[name]) != {(rep, i) for rep in (0, 1) for i in range(len(inputs))}
                or total["tokens"] != sum(len(value["ids"]) for value in records[name].values())
                or attempts != 2*len(inputs) or attempts < 1 or not 0 <= total["correct"] <= attempts
                or not math.isfinite(elapsed) or elapsed <= 0 or total["tokens"] < attempts):
            raise ValueError("Invalid denominator for GPU cost")
        source = {FOLDED: "compact", REUSE: NAMES["scores"]}.get(checkpoint)
        setup = {FOLDED: info["base_seconds"], REUSE: info["score_seconds"]}.get(checkpoint, 0.)
        charged = elapsed+setup
        right = total["correct"]
        row = dict(method=name, attempts=attempts, output_tokens=total["tokens"], correct=right,
                   timed_seconds=elapsed, projection_setup_seconds=setup, charged_seconds=charged,
                   charged_gpu_s_per_1000=1000*charged/total["tokens"],
                   charged_gpu_s_per_correct=charged/right if right else "",
                   folded_matrix_bytes=info["projection_bytes"] if source else 0,
                   score_history_bytes=info["history_bytes"] if checkpoint == REUSE else 0,
                   all_policies_peak_bytes=peak, direct_control="", first_faster_request_count="")
        if source:
            direct = source+"/"+policy
            row.update(direct_control=direct,
                       first_faster_request_count=boundary(setup, attempts, by_name[direct]["seconds"], elapsed))
        payload = dict.fromkeys(storage(1, 1, 0), 0)
        if checkpoint == REUSE:
            for (_, i), answer in records[name].items():
                block = storage(len(inputs[i]), len(answer["ids"]), answer["rounds"])
                for key, value in block.items():
                    payload[key] += value
        results.append(dict(row, **payload))
    return results


def checked(folder, root, study, tokenizer):
    data, runs, totals, records, _ = verified_results(folder, root, study, tokenizer)
    info = read(folder/"controlled"/"checks.json")["scores"]
    return costs(data, info, runs["controlled"]["peak"], totals, records)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    for key in ("root", "study", "folder", "tokenizer"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    print(export(checked(args.folder, args.root, args.study, tok)), end="")
