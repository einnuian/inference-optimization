"""Score candidate-specific successor evidence on disjoint Compact trajectories."""
from __future__ import annotations

import os

import torch
from torch.nn import functional as F

from ..candidate_retention import write_json, sha_file
from .artifacts import read
from .best import reference
from .extension import visits
from .fork import progress_on_reference
from .greedy_states import validate
from .leaf_report import paired, resample
from .paired import export
from .route_inputs import arguments, compact_tables, TRAIN, VALID
from .successor import MODES, conditional, fit, inputs, observations

SCALES = (1., .5, 2/3, .8, 1.25, 1.5)


def counts(log_scores, truth):
    """Evaluate all policies at every anchor. Each path chooses its own next anchor."""
    if not log_scores:
        raise ValueError("No policies")
    n, d = truth.shape
    names = tuple(log_scores)
    x = torch.cat(list(log_scores.values()))
    if x.shape != (n*len(names), d, 16, 16):
        raise ValueError("Unexpected proposal lengths")
    tree = reference(x, 31)
    work = progress_on_reference(tree, truth.repeat(len(names), 1),
                                 torch.arange(n, 0, -1).repeat(len(names)))
    steps = work.view(len(names), n)
    ceiling = (truth >= 0).long().cumprod(1).sum(1)+1
    if (steps > ceiling).any():
        raise ValueError("Path exceeded its first missing candidate")
    return {k: len(visits(v)) for k, v in zip(names, steps.tolist(), strict=True)}


def train(rows, modes=MODES):
    """Choose the fixed scale by training calls. Fit the other policies by likelihood."""
    totals = dict.fromkeys(SCALES, 0)
    sample = []
    for r in rows:
        if not r.table:
            continue
        x, y = r.table["scores"], r.table["target"]
        sample.append(observations(inputs(x), y))
        table = {t: (x.float()*t).log_softmax(-1) for t in SCALES}
        observed = counts(table, y)
        if (observed[1.] != r.limits["original"] or observed[.5] != r.limits["half"]):
            raise ValueError("Independent training counts changed")
        for k, v in observed.items():
            totals[k] += v
    chosen = min(totals, key=totals.get)
    return fit(sample, modes), chosen, totals


def score(model, scale, item):
    common = dict(prompt=item.key, source=item.stratum, **{k: item.limits[k] for k in
                  ("original", "half", "fixed", "confidence", "chain")})
    modes = tuple(model.coefficients)
    extra = dict.fromkeys(("train_scale", *modes), 0)
    metrics = {name+"_"+metric: 0 for name in modes for metric in ("nll", "correct")}
    if not item.table:
        return dict(**common, **extra, **metrics, labels=0, present=0)
    x, y = item.table["scores"], item.table["target"]
    features = inputs(x)
    logp = {mode: model.apply(features, mode) for mode in modes}
    logp["train_scale"] = (x.float()*scale).log_softmax(-1)
    measured = counts(logp, y)
    if min(measured.values()) < item.limits["choose_shortlist"]:
        raise ValueError("Impossible path count")
    # Supervise only after building trees from the proposal.
    visible, labels = observations(features, y)
    for mode in modes:
        l = conditional(visible, mode, model.coefficients[mode])
        metrics[mode+"_nll"] = float(F.nll_loss(l, labels, ignore_index=-1, reduction="sum"))
        metrics[mode+"_correct"] = int((l.argmax(-1) == labels).sum())
    return dict(**common, **(extra | measured), **metrics, labels=len(labels), present=int((labels >= 0).sum()))


def compare(rows):
    weights = resample([x["source"] for x in rows])
    results = []
    for base in ("original", "half", "fixed", "confidence", "train_scale", "current", "rotated"):
        a, b = ([x[name] for x in rows] for name in (base, "aligned"))
        if sum(b) == 0:
            raise ValueError("No measurable answer")
        results.append(dict(reference=base, baseline=sum(a), aligned=sum(b),
                            break_even_ratio=sum(a)/sum(b), **paired(a, b, weights)))
    return results


def split(cases, n=TRAIN, m=VALID):
    if n < 1 or m < 1 or [item.key for item in cases] != list(range(n+m)):
        raise ValueError("Unexpected case order or train/validation size")
    return cases[:n], cases[n:]


def run(args, *, modes=MODES, contrast=compare):
    if args.cohort != "compact":
        raise ValueError("Use the registered 512/128 Compact split")
    validate(read(args.states/"inputs.json"))
    cases, source = compact_tables(args)
    training, validation = split(cases)
    model, scale, totals = train(training, modes)
    args.out.mkdir(parents=True, exist_ok=False)
    fit_record = dict(mass=model.mass.tolist(), coefficients={k: v.tolist() for k, v in model.coefficients.items()},
                      total=model.population, present=model.present, chosen=scale, calls=totals)
    write_json(args.out/"parameters.json", fit_record)
    print("TRAIN", fit_record, flush=True)
    rows = [score(model, scale, case) for case in validation]
    contrasts = contrast(rows)
    files = {}
    for name, data in (("validation", rows), ("effects", contrasts)):
        dest = args.out/(name+".csv")
        dest.write_text(export(data))
        files[dest.name] = sha_file(dest)
    files["parameters.json"] = sha_file(args.out/"parameters.json")
    write_json(args.out/"complete.json", dict(study=args.cohort, inputs=source, files=files,
               job=os.environ["SLURM_JOB_ID"], release=os.environ["REUSE_COMMIT"]))
    print("VALIDATE", contrasts, flush=True)


if __name__ == "__main__":
    run(arguments())
