"""Cross grouped DSpine proposals with interleaved Qwen projections on one GPU."""
from __future__ import annotations

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from . import golem_records, golem_study, packet_checks, tile_graph
from .artifacts import digest, source
from .golem_study import BASE, BATCHED, SERIAL
from .native_panel import begin, finish
from .packet_layout import CAPACITY

PROJECT = "dspine/interleaved-31"
BOTH = "dspine/batched-interleaved-31"
METHODS = {**golem_study.METHODS, PROJECT: tile_graph.TREE, BOTH: tile_graph.TREE}
WIDE = "dspine/wide-31"
GROUP_WIDE = "dspine/batched-wide-31"
ALL = {**METHODS, WIDE: tile_graph.TREE, GROUP_WIDE: tile_graph.TREE}
SOURCE = {SERIAL: SERIAL, BASE: BASE, BATCHED: BATCHED, PROJECT: BASE,
          BOTH: BATCHED, WIDE: BASE, GROUP_WIDE: BATCHED}
PAIRS = ((BASE, PROJECT), (BATCHED, BOTH), (PROJECT, BOTH), (BASE, BOTH), (SERIAL, BOTH))
PROGRAM = "golem-cross-v1"
FULL = "golem-six-v1"


def interaction(cells, count, *, wide=False):
    """Keep both passes and all four methods together for each resampled quartet."""
    if count not in (4, 24, 96):
        raise ValueError("Expected registered quartets")
    means = {}
    single, combined_method = (WIDE, GROUP_WIDE) if wide else (PROJECT, BOTH)
    for method in (BASE, BATCHED, single, combined_method):
        means[method] = np.array([sum(cells[method, r, 4, i]["seconds"] for r in (0, 1)) / 2
                                  for i in range(0, count, 4)])
    base = means[BASE]
    draft = base - means[BATCHED]
    verifier = base - means[single]
    combined = base - means[combined_method]
    extra = combined - draft - verifier
    n = len(base)
    lo = hi = None
    if n > 1:
        draws = np.random.default_rng(20261231).integers(n, size=(10000, n))
        lo, hi = np.quantile(1000*extra[draws].mean(1), [.025, .975])
    return [dict(quartets=n, baseline_ms=1000*base.mean(), draft_saved_ms=1000*draft.mean(),
                 verifier_saved_ms=1000*verifier.mean(), combined_saved_ms=1000*combined.mean(),
                 extra_saved_ms=1000*extra.mean(), extra_low=lo, extra_high=hi)]


def routes(baseline, alternate, group):
    """Select the two switches independently before entering the measured call."""
    if baseline is alternate or group is None:
        raise ValueError("Require two verifier schedules and an active draft group")
    return {SERIAL: (baseline, None), BASE: (baseline, None), BATCHED: (baseline, group),
            PROJECT: (alternate, None), BOTH: (alternate, group)}


def qualification(alternate, drafts, group, warm, eos):
    for bank, start in zip(alternate.banks, packet_checks.LENGTHS, strict=True):
        bank.storage[..., start:start+32, :].fill_(float("nan"))
    extra = dict(products=packet_checks.products(alternate),
                 groups=packet_checks.challenges(alternate, warm, (tile_graph.TREE,)))
    extra["warm"] = golem_study.warmup(
        alternate, drafts, warm, eos, group, methods={k: tile_graph.TREE for k in (BASE, BATCHED)})
    return extra


def qualify(baseline, drafts, group, warm, eos, checks, *, include_wide=False):
    alternate = tile_graph.interleaved(baseline)
    checks["interleaved"] = qualification(alternate, drafts, group, warm, eos)
    dispatch = routes(baseline, alternate, group)
    if include_wide:
        wide = tile_graph.alternate(baseline, wide=True)
        checks["wide"] = qualification(wide, drafts, group, warm, eos)
        dispatch.update({WIDE: (wide, None), GROUP_WIDE: (wide, group)})
    validate_checks(checks, include_wide=include_wide)
    for name in dispatch:
        drafts[name] = drafts[SOURCE[name]]
    return dispatch


def validate_checks(checks, *, include_wide=False):
    golem_study.validate_checks(checks)
    for key in (("interleaved", "wide") if include_wide else ("interleaved",)):
        validate_alternate(checks, checks[key])


def validate_alternate(checks, extra):
    packet_checks.validate(extra["groups"], (tile_graph.TREE,))
    if (extra["products"] != checks["products"] or
            extra["warm"] != {k: checks["warm"][k] for k in (BASE, BATCHED)}):
        raise ArithmeticError("Changed warmup tokens, paths or product qualifications")


def reconcile(folder, data, rows):
    file = folder/"paths.jsonl"
    audits = golem_study.read_rows(file)
    wide = (WIDE, GROUP_WIDE) if data["program"] == FULL else None
    stats = golem_records.verify(data, rows, audits, SERIAL, BASE, BATCHED,
                                 interleaved=(PROJECT, BOTH), wide=wide)
    return dict(paths=sha_file(file), stats=stats, components=golem_study.components(audits))


def validate(folder, data, rows, checks):
    validate_checks(checks, include_wide=data["program"] == FULL)
    audited = reconcile(folder, data, rows)
    if any(digest(checks[k]) != digest(v) for k, v in audited.items()):
        raise ArithmeticError("Changed factorial replay or component clocks")


@torch.inference_mode()
def run(args, data):
    source(args.root)
    plan, folder, info = begin(args, "controlled")
    include_wide = data["program"] == FULL
    methods = ALL if include_wide else METHODS
    if (plan != data or data["program"] not in (FULL, PROGRAM) or data["methods"] != list(methods)
            or data["layouts"] != {k: list(v) for k, v in methods.items()}
            or max(max(map(len, data["inputs"])), sum(map(len, data["warm"]))) + data["cap"] + 63 > CAPACITY):
        raise ValueError("Changed Golem factorial methods or context limits")
    write_json(folder/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    eos = set(data["eos"])
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    engine, drafts, group, checks = golem_study.prepare(args.root, data, warm, eos)
    dispatch = qualify(engine, drafts, group, warm, eos, checks, include_wide=include_wide)
    print("QUALIFIED", digest(checks), flush=True)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    golem_study.evaluate(folder, engine, data, prompts, drafts, eos, group,
                         methods=methods, routes=dispatch)
    info.update(evaluation_peak=torch.cuda.max_memory_allocated())
    checks.update(reconcile(folder, data, golem_study.read_rows(folder/"timing.jsonl")))
    finish(folder, info, checks)
