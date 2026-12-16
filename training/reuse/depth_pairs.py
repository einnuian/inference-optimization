"""Measure branching on frozen answers and bound possible gains from additional slots."""
from __future__ import annotations

from dataclasses import asdict
import os

from ..candidate_retention import sha_file, write_json
from .depth_effects import DEPTHS, advance, contrasts, extension_bound
from .extension import visits
from .leaf_report import paired, resample
from .paired import export
from .route_inputs import arguments, compact_tables, math_tables, CAP, COMPLETE, TRAIN

MODEL = {"spine": "dspine", "compact": "compact"}


def properties(steps):
    path = visits(steps)
    ceiling = extension_bound(steps, 7, 15) if steps else dict(
        calls=0, extendible=0, full_tail=0, ideal=0)
    if ceiling["calls"] != len(path):
        raise ArithmeticError("Incorrect initial call count")
    return ceiling


def summarize(arm, reference, proposed, weights):
    if len(reference) != len(proposed) or not reference or sum(proposed) <= 0:
        raise ValueError("Incomplete or empty comparison")
    return dict(**arm, prompts=len(reference), start=sum(reference), end=sum(proposed),
                break_even_ratio=sum(reference)/sum(proposed), **paired(reference, proposed, weights))


def analyze(model, cap, items):
    deviations, limits = [], []
    if model not in MODEL or cap not in (CAP, COMPLETE) or not items:
        raise ValueError("Unknown cohort")
    for x in items:
        meta = dict(model=MODEL[model], horizon=cap, prompt=x.key, stratum=x.stratum)
        if model == "compact":
            if x.table:
                rules = advance(x.table["scores"], x.table["target"], four=False)
            else:
                rules = {"chain": [], "global": []}
            for policy, steps in rules.items():
                result = properties(steps)
                if result["calls"] != x.limits["original" if policy == "global" else policy]:
                    raise ValueError("Different Compact path")
                limits.append(dict(**meta, policy=policy, **result))
        else:
            output = {d: advance(x.table["scores"][:, :d], x.table["target"][:, :d]) for d in DEPTHS}
            if (len(visits(output[31]["global"])) != x.limits["original"]
                    or len(visits(output[31]["chain"])) != x.limits["chain"]):
                raise ValueError("Different DSpine path")
            for a, b, cutoff, effect in contrasts(output):
                deviations.append(dict(**meta, before=a, after=b, cutoff=cutoff, **asdict(effect)))
    return deviations, limits


def paired_rows(rows, *, extension):
    if not rows:
        return []
    key = lambda v: (v["model"], v["horizon"])
    groups = sorted({key(v) for v in rows})
    out = []
    for model, cap in groups:
        panel = [v for v in rows if key(v) == (model, cap)]
        ids = sorted({v["prompt"] for v in panel})
        choices = {v["prompt"]: v["stratum"] for v in panel}
        if any(v["stratum"] != choices[v["prompt"]] for v in panel):
            raise ValueError("Conflicting strata")
        weights = resample([choices[i] for i in ids])
        treatments = ([(p, k) for p in ("chain", "global") for k in ("full_tail", "ideal")]
                      if extension else sorted({(r["before"], r["after"]) for r in panel}))
        if len(treatments) != (4 if extension else 21):
            raise ValueError("Missing policy comparison")
        for a, b in treatments:
            part = sorted([r for r in panel if (r["policy"] == a if extension else
                           (r["before"], r["after"]) == (a, b))], key=lambda x: x["prompt"])
            if [r["prompt"] for r in part] != ids:
                raise ValueError("Repeated or unmatched prompt")
            left, right = ("calls", b) if extension else ("start", "end")
            fields = ("extendible",) if extension else ("advanced", "shorter", "unchanged", "gained",
                                                       "lost", "beneficial", "harmful", "beyond")
            meta = dict(model=model, horizon=cap, before=a, after=b)
            sums = {k: sum(v[k] for v in part) for k in fields}
            result = summarize(meta, [v[left] for v in part], [v[right] for v in part], weights)
            out.append(dict(**result, **sums))
    return out


def run(args):
    if args.cohort == "math":
        tables, sources = math_tables(args)
    else:
        ordered, sources = compact_tables(args)
        tables = {("compact", CAP): ordered[TRAIN:]}
    args.out.mkdir(parents=True, exist_ok=False)
    deltas, limits = [], []
    for (key, cap), batch in sorted(tables.items()):
        a, b = analyze(key, cap, sorted(batch, key=lambda x: x.key))
        deltas += a
        limits += b
        print("DEPTH", key, cap, len(batch), len(a), len(b), flush=True)
    checks = {}
    for title, rows, extension in (("changes", deltas, False), ("ceilings", limits, True)):
        if not rows:
            continue
        for name, values in ((title, rows), (title+"-summary", paired_rows(rows, extension=extension))):
            dest = args.out/(name+".csv")
            dest.write_text(export(values))
            checks[name] = dict(sha256=sha_file(dest), rows=len(values))
    write_json(args.out/"complete.json", dict(study=args.cohort, source=sources, files=checks,
               job=os.environ["SLURM_JOB_ID"], release=os.environ["REUSE_COMMIT"]))


if __name__ == "__main__":
    run(arguments())
