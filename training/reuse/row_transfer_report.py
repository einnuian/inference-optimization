"""Print JSON lines for one source audit and four fixed math comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import mean
import sys

import torch

from ..candidate_retention import sha_file
from . import row_transfer as transfer
from .artifacts import digest
from .pool_math import BASE
from .quality_cases import RUN
from .quartet_width import compile_answer
from .route_inputs import CAP, COMPLETE, RULES, math_tables

# From quartets-math-14457102.csv, using each quartet's fixed32 finish times.
# Fields are rounds, live request visits, eligible rounds and directed transfers.
PUBLISHED = {
    ("spine", COMPLETE): (198, 454, 105, 948),
    ("compact", COMPLETE): (772, 1895, 477, 4100),
    ("spine", CAP): (68, 202, 53, 506),
    ("compact", CAP): (246, 832, 215, 2254),
}


def best(effects, key):
    """Keep the original widths on zero gain. Break positive ties in route order."""
    choice = max(effects, key=key, default=None)
    return choice if choice and key(choice) > 0 else None


def signs(effects, x, y):
    """Rows and columns follow negative, zero and positive order."""
    table = [[0]*3 for _ in range(3)]
    def index(v):
        return 1 + (v > 0) - (v < 0)
    for e in effects:
        table[index(getattr(e, x))][index(getattr(e, y))] += 1
    return table


def selections(studies):
    """Count decisions at common states, without summing overlapping savings."""
    names = ("keep", *transfer.RULES, "oracle_tokens", "oracle_rounds")
    selected = {name: Counter() for name in names}
    for study in studies:
        for _, moves in groupby(study.effects, key=lambda e: e.round):
            menu = list(moves)
            picks = {name: next((e for e in menu if name in e.chosen), None)
                     for name in transfer.RULES}
            picks["keep"] = None
            picks["oracle_tokens"] = best(menu, lambda e: e.tokens)
            picks["oracle_rounds"] = best(menu, lambda e: e.rounds)
            scores = [0] + [e.rounds for e in menu]
            optimum = max(scores)
            tied = scores.count(optimum) > 1
            for name, e in picks.items():
                rounds, active = (e.rounds, e.active) if e else (0, 0)
                selected[name].update(edits=int(e is not None), fewer_rounds=int(rounds > 0),
                                      more_rounds=int(rounds < 0), fewer_visits=int(active > 0),
                                      more_visits=int(active < 0), below_best=int(rounds < optimum),
                                      tied_best=int(rounds == optimum and tied))
    return selected


def single(study):
    """Take the first positive causal action or the best hindsight action once."""
    def outcome(choices):
        return dict(rounds=study.rounds-(mean(e.rounds for e in choices) if choices else 0),
                    active=study.active-(mean(e.active for e in choices) if choices else 0),
                    edits=int(bool(choices)))

    def uniform(t):
        return outcome([e for e in study.effects if e.round == t])

    # The static control draws at round zero. Matched controls use the rule's timing.
    yield "uniform_first", uniform(0)
    for name in transfer.RULES:
        e = next((e for e in study.effects if name in e.chosen), None)
        yield name, outcome([e] if e else [])
        yield "uniform_at_"+name, uniform(e.round if e else None)
    for key in ("rounds", "active"):
        e = best(study.effects, lambda e: getattr(e, key))
        yield "oracle_"+key, outcome([e] if e else [])


def aggregate(groups):
    """Accumulate complete routes across disjoint quartets only."""
    groups = tuple(groups)
    if not groups or len({a.key for g in groups for a in g}) != 4*len(groups):
        raise ValueError("Expected disjoint quartets")
    studies = [transfer.study(g) for g in groups]
    live = Counter(k for s in studies for k in s.live)
    effects = [e for s in studies for e in s.effects]
    keep = dict(rounds=sum(s.rounds for s in studies), active=sum(s.active for s in studies))
    keep["rows"] = keep["active"]*32
    once, repeated = {}, {}

    def add(dest, name, result, baseline):
        if (result["rounds"] < baseline.floor_rounds or result["active"] < baseline.floor_active):
            raise ArithmeticError("A feasible allocation beat the relaxed bound")
        totals = dest.setdefault(name, dict(rounds=0, active=0, rows=0, edits=0, saved_by_group=[]))
        for key, value in result.items():
            totals[key] += value
        totals["rows"] += result["active"]*32
        totals["saved_by_group"].append(baseline.rounds-result["rounds"])

    for group, study in zip(groups, studies, strict=True):
        for name, result in single(study):
            add(once, name, result, study)
        for name in transfer.RULES:
            add(repeated, name, transfer.rollout(group, name), study)

    return dict(keep=keep, live=dict(live), eligible=sum(v for k, v in live.items() if k >= 2),
                transfers=len(effects), advance_changed=sum(e.moved for e in effects),
                offset_only=sum(e.moved and not e.changed_finish for e in effects),
                hidden_finish=sum(e.changed_finish and not e.rounds for e in effects),
                tokens_by_rounds=signs(effects, "tokens", "rounds"),
                tokens_by_active=signs(effects, "tokens", "active"),
                active_by_rounds=signs(effects, "active", "rounds"),
                at_baseline_states=selections(studies), single=once, repeated=repeated,
                relaxed_floor=dict(rounds=sum(s.floor_rounds for s in studies),
                                   active=sum(s.floor_active for s in studies)))


def screen(model, cap, items, *, bound=False):
    ordered = sorted(items, key=lambda x: x.key)
    if ([(x.key, x.stratum) for x in ordered] != [(i, str(i % 4)) for i in range(24)]
            or (model, cap) not in PUBLISHED):
        raise ValueError("Expected the registered 24 development answers")
    answers = [compile_answer(x) for x in ordered]
    groups = [answers[i:i+4] for i in range(0, 24, 4)]
    result = aggregate(groups)
    actual = (result["keep"]["rounds"], result["keep"]["active"],
              result["eligible"], result["transfers"])
    if actual != PUBLISHED[model, cap]:
        raise ValueError("The fixed-width control differs from the published route")
    if bound:
        from .row_exchange_bound import certify
        result["optimal"] = [certify(g) for g in groups]
        for i, key in enumerate(("rounds", "active")):
            exact = sum(o[key][key] for o in result["optimal"])
            if (not result["relaxed_floor"][key] <= exact <= result["keep"][key]
                    or any(exact > c[key] for c in result["repeated"].values())
                    or sum(o["keep"][i] for o in result["optimal"]) != result["keep"][key]):
                raise ArithmeticError("Search certificate disagrees with replay")
    return dict(model=model, horizon=cap, **result)


def provenance(source):
    """Keep the original grid identities and separate teacher and DSpine drift."""
    audit = [source["audit"][i] for i in range(24)]
    routes = {}
    for name in RULES:
        rows = [a["routes"][name] for a in audit]
        diff = Counter()
        for r in rows:
            diff.update(r["differences"])
        routes[name] = dict(differences=diff, calls=sum(r["calls"] for r in rows),
                            table_calls=sum(r["table_calls"] for r in rows),
                            changed_routes=sum(not r["same_route"] for r in rows))
    env = source["parts"][0]["environment"]
    teacher = [a["teacher_changes"] for a in audit]
    return dict(reference_job=RUN, grid_receipts=BASE, source_sha256=digest(source),
                **{k: env[k] for k in ("protocol", "study", "release", "spine", "compact")},
                teacher_changes=sum(teacher), changes_by_key=teacher, dspine_full_width32_live=routes,
                answer_tokens=sum(a["tokens"] for a in audit), torch=str(torch.__version__),
                threads=torch.get_num_threads(), analysis_release=os.getenv("REUSE_COMMIT"),
                replay_sha256=sha_file(Path(transfer.__file__)), report_sha256=sha_file(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "reference", "grids"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--bound", action="store_true", help="Certify the repeated-transfer optima")
    args = parser.parse_args()
    for shard, expected in enumerate(BASE):
        if sha_file(args.grids/f"part-{shard:02}"/"complete.json") != expected:
            raise ValueError("Changed math grid receipt")
    with redirect_stdout(sys.stderr):
        tables, source = math_tables(args)
    print(json.dumps(dict(source=provenance(source)), sort_keys=True), flush=True)
    for model, cap in PUBLISHED:
        print(json.dumps(screen(model, cap, tables[model, cap], bound=args.bound), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
