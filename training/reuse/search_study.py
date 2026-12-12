"""Audit best-first search with synthetic ties and real first-order grids."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import device_info, read
from .best import audit, layout, reference
from .extension import visits
from .fork import pack, progress_on_reference
from .frontier import certificate
from .movements import accepted_rows
from .paired import export
from .trajectory import TRACE_SHA
from .tree_replay import tables


def check_layout(tree, labels, steps):
    """Distinguish a hard guarantee at every leaf from the cost on accepted paths."""
    mask = accepted_rows(tree, labels)
    used = set(visits(steps.tolist())[:-1])
    stats = Counter()
    for i, parents in enumerate(tree.parent.tolist()):
        runs, order = layout(parents)
        stats["can_use_two"] += int(runs <= 2)
        stats["max_runs"] = max(stats["max_runs"], runs)
        if i not in used:
            continue
        selected = torch.nonzero(mask[i]).flatten().tolist()
        inverse = {k: j for j, k in enumerate(order)}
        changed = [inverse[k] for k in selected]
        if len(changed) != int(steps[i]) or sorted(changed) != changed:
            raise ValueError("Layout changed the path")
        starts = sum(b != a+1 for a, b in zip(changed, changed[1:]))
        stats["beyond_two"] += int(starts >= 2)
        stats["updates"] += 1
        stats["rank_dirty"] += sum(k != j for j, k in enumerate(selected))
        stats["layout_dirty"] += sum(k != j for j, k in enumerate(changed))
        stats["layout_updates"] += int(starts > 0)
    return dict(stats)


def study(scores, labels, rows, device="cpu"):
    n = len(scores)
    if len(labels) != n or labels.shape != scores.shape[:2] or not n:
        raise ValueError("Missing target labels")
    logp = scores.to(device).float().log_softmax(-1)
    if device == "cuda":
        from .best_kernel import from_logp
        full = audit(from_logp(logp, rows), logp)
    else:
        full = reference(logp, rows)
    approx = pack(scores, rows=rows, alternatives=2, path_order=True)
    double = scores.double().log_softmax(-1)
    cert = certificate(full, double)
    if (cert.omitted-cert.weakest > .0001).any():
        raise ValueError("FP32 search departed from the double-precision frontier")
    left = torch.arange(n, 0, -1)
    a = progress_on_reference(full, labels, left)
    b = progress_on_reference(approx, labels, left)
    return dict(nodes=rows, starts=n, exact_count=int(cert.optimal().sum()),
                best_rounds=len(visits(a.tolist())), restricted_rounds=len(visits(b.tolist())),
                shorter=int((b<a).sum()), longer=int((b>a).sum()),
                **check_layout(full, labels, a))


def stress():
    from .best_kernel import from_logp, search
    from .tile_bench import measurement
    results = {}
    random = torch.Generator(device="cuda").manual_seed(37)
    for d, rows in ((7, 7), (7, 15), (15, 15), (15, 31)):
        x = 3*torch.randn((16, d, 16, 16), generator=random, device="cuda")
        x[0] = 0.
        x[1] = -1e4
        x[1, :, :, 1] = 1e4
        x[2] = x[2].round()
        logp = x.log_softmax(-1)
        audit(from_logp(logp, rows), logp)
        values = x[-1:]
        result = measurement(dict(best=lambda: search(values, rows),
                             restricted=lambda: pack(values, rows=rows, alternatives=2, path_order=True)))
        results[f"{d}-{rows}"] = result
        print("TIMINGS", d, rows, result["microseconds"], flush=True)
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True, choices=("A6000", "L40", "L40S", "cpu"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--inputs", type=Path, nargs=2, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    gpu = args.gpu != "cpu"
    identity = device_info(args.gpu) if gpu else {"gpu": "cpu"}
    times = stress() if gpu else {}
    records = []
    for j, path in enumerate(args.inputs):
        if (read(path/"study.json")["reference"] == TRACE_SHA) != (j == 0):
            raise ValueError("Provide the first ten and then the other twenty")
        for _, data in tables(path):
            idx = len(records)//2+1
            for rows in (15, 31):
                results = study(data["scores"], data["target"], rows, "cuda" if gpu else "cpu")
                records.append(dict(prompt=idx, **results))
            if idx%10 == 0:
                print("Checked", idx, "prompts", flush=True)
    f = args.out/"best.csv"
    f.write_text(export(records))
    write_json(args.out/"study.json", dict(identity=identity, timings=times,
               sources=[sha_file(x/"study.json") for x in args.inputs], sha256=sha_file(f)))


if __name__ == "__main__":
    main()
