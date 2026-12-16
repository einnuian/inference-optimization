"""Compare fixed and adaptive row allocation on frozen development groups."""
from __future__ import annotations

import os
import torch

from ..candidate_retention import sha_file, write_json
from .leaf_report import paired, resample
from .paired import export
from .quartet_width import BASE, RULES, compile_answer, simulate
from .route_inputs import CAP, TRAIN, VALID, arguments, compact_tables, math_tables


def compare(rows, ref):
    """Preserve quartets during resampling, including all four completion times."""
    keys = ("group", "tokens", "lower")
    if (not rows or len(rows) != len(ref) or len({x["group"] for x in rows}) != len(rows)
            or any(x[k] != y[k] for x,y in zip(rows, ref, strict=True) for k in keys)):
        raise ValueError("Duplicate or unpaired group")
    weights = resample([0]*len(rows))
    result = dict(groups=len(rows), tokens=sum(x["tokens"] for x in rows),
                  lower=sum(x["lower"] for x in rows), unequal=sum(x["unequal"] for x in rows))
    for k in ("rounds", "active", "rows"):
        a = [x[k] for x in ref]
        b = [x[k] for x in rows]
        result[k] = sum(b)
        result.update({k+"_"+s: v for s,v in paired(a, b, weights).items()})
    return result


def analyze(items):
    if len(items) not in (24, VALID):
        raise ValueError("Only the six math or 32 short development groups are registered")
    order = sorted(items, key=lambda x: x.key)
    offset = TRAIN if len(order) == VALID else 0
    if [x.key for x in order] != list(range(offset, offset+len(items))):
        raise ValueError("Changed split or missing case")
    answers = [compile_answer(item) for item in order]
    groups = [answers[i:i+4] for i in range(0, len(answers), 4)]
    detail, summary = [], []
    for base in BASE:
        observed = {}
        for rule in RULES:
            rows = [dict(group=g[0].key//4, **simulate(g, base, rule)) for g in groups]
            observed[rule] = rows
            detail.extend(dict(base=base, rule=rule, **r) for r in rows)
        if base == 32 and sum(x["active"] for x in observed["fixed"]) != sum(
                item.limits["original"] for item in order):
            raise ValueError("Different reference call count")
        for rule, rows in observed.items():
            against = ["fixed"]
            if rule in ("mass_reuse", "history_reuse"):
                against.append("equal_reuse")
            if rule in ("history", "relative", "history_reuse"):
                against.append("mass_reuse" if rule.endswith("_reuse") else "mass")
            for ref in against:
                summary.append(dict(base=base, rule=rule, ref=ref, **compare(rows, observed[ref])))
    return detail, summary


def main():
    args = arguments()
    if args.cohort == "math":
        tables, receipt = math_tables(args)
    else:
        items, receipt = compact_tables(args)
        tables = {("compact", CAP): items[TRAIN:]}
    args.out.mkdir(parents=True, exist_ok=False)
    groups, pairs = [], []
    for (model, horizon), items in sorted(tables.items()):
        details, summary = analyze(items)
        for destination, source in ((groups, details), (pairs, summary)):
            destination.extend(dict(cohort=args.cohort, model=model, horizon=horizon, **x) for x in source)
        print("GROUPS", model, horizon, len(items), flush=True)
    files = {}
    for name, records in (("groups",groups), ("pairs",pairs)):
        dest = args.out/(name+".csv")
        dest.write_text(export(records))
        files[name] = dict(sha256=sha_file(dest), count=len(records))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
               threads=torch.get_num_threads(), source=receipt, files=files))


if __name__ == "__main__":
    main()
