"""Compare four rankings, learned edits and hindsight bounds on the same answers."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .discount import RULES
from .full_grid import grid
from .leaf_prediction import POLICIES, evaluate, example, fit
from .leaf_report import paired, resample
from .paired import export
from .ranking_bounds import count

BOUNDS = ("starts", "chain", *RULES, "stop_half", "choose_two", "choose_four",
          "longest_shortlist", "choose_shortlist", "perfect_depth")


def checked_grid(table, answer, depth):
    """Validate the labels independently, including the token after each correction."""
    if len(answer) == 1:
        if table:
            raise ValueError("One token needs zero checks")
        return {}
    if set(table) != {"scores", "candidates", "target"}:
        raise ValueError("Unexpected fields in proposal table")
    rebuilt = grid(table["candidates"], table["scores"], answer, depth)
    if ((table["candidates"] >= 151936).any() or table["target"].dtype != torch.long
            or not torch.equal(table["target"], rebuilt["target"])):
        raise ValueError("Incorrect lane labels or token range")
    return rebuilt


def limits(table, cap):
    """Follow the most likely successor from the root, then check by prefix composition."""
    if not table:
        return dict.fromkeys(BOUNDS, 0)
    truth, scores = table["target"], table["scores"]
    size = len(truth)
    lanes = scores.argmax(-1)
    greedy = torch.zeros(size, dtype=torch.long)
    route = []
    for slot in range(lanes.size(1)):
        greedy = lanes[torch.arange(size), slot, greedy]
        route.append(greedy)
    matched = (torch.stack(route, dim=1) == truth).long().cumprod(1).sum(1)
    steps = torch.minimum(matched+1, torch.arange(size, 0, -1))
    observed = count(dict(**table, chain=steps.tolist()), cap=cap)
    if tuple(observed) != BOUNDS:
        raise ValueError("Unexpected bounds")
    return observed


@dataclass(frozen=True)
class Input:
    key: int
    stratum: str
    limits: dict
    table: dict


def choose_ranking(training):
    """Break ties using the registered order. Do not read any validation row."""
    if not training or len(set(x.key for x in training)) != len(training):
        raise ValueError("Missing or duplicate training inputs")
    return min(RULES, key=lambda r: sum(x.limits[r] for x in training))


def trial(training, testing, cap, rules=RULES):
    """Fit independent predictors for each tree while keeping both splits fixed."""
    overlap = set(x.key for x in training) & set(x.key for x in testing)
    if overlap or not testing or len({x.key for x in testing}) != len(testing):
        raise ValueError("Repeated prompt or missing test")
    selected = choose_ranking(training)
    for ranking in rules:
        def build(x):
            e = example(str(x.key), x.table, cap=cap, rule=ranking)
            if int(e.labels.tails[0]) != x.limits[ranking]:
                raise ValueError("The policy used the wrong baseline")
            return e
        trained = fit([build(x) for x in training if x.table])
        for x in testing:
            if x.table:
                records = evaluate(build(x), trained, attribution=True)
            else:
                records = (dict(prompt=str(x.key), policy=p, starts=0, baseline=0, longest=0,
                                oracle=0, calls=0, edits=0, altered=0, saved=0, harmed=0,
                                mse=0., fit_hits=trained.count, training=len(trained.training),
                                beneficial=0, harmful=0, saved_calls=0, extra_calls=0)
                           for p in POLICIES)
            for r in records:
                if (r["oracle"] < x.limits["choose_shortlist"] or r["starts"] != x.limits["starts"]
                        or r["calls"]-r["baseline"] != r["extra_calls"]-r["saved_calls"]):
                    raise ValueError("Action accounting or shortlist bound violated")
                yield dict(stratum=x.stratum, cap=cap, ranking=ranking,
                           selected=int(selected == ranking), **r)


def folds(rows):
    """Leave out each question-length quartile in turn, retaining 18 math questions."""
    if (sorted(x.key for x in rows) != list(range(24)) or
            any(x.stratum != str(x.key % 4) for x in rows)):
        raise ValueError("Expected six questions in each of the four quartiles")
    for q in range(4):
        yield [x for x in rows if x.key % 4 != q], [x for x in rows if x.key % 4 == q]


def compare(rows, evaluation):
    """Compare each policy with its own fixed and acceptance-based controls."""
    order = sorted(evaluation, key=lambda x: x.key)
    expected = len(order)*len(RULES)*len(POLICIES)
    if len(rows) != expected or len({x.key for x in order}) != len(order):
        raise ValueError("Incomplete policy comparison")
    weights = resample([x.stratum for x in order])
    for rule in (*RULES, "selected"):
        part = [r for r in rows if (r["selected"] if rule == "selected" else r["ranking"] == rule)]
        indexed = {(int(r["prompt"]), r["policy"]): r for r in part}
        if (len(indexed) != len(part) or
                set(indexed) != {(x.key, p) for x in order for p in POLICIES}):
            raise ValueError("Duplicate or missing policy")
        def values(p, field="calls"):
            return [indexed[x.key, p][field] for x in order]
        for p in POLICIES:
            calls = values(p)
            out = dict(ranking=rule, policy=p, prompts=len(calls), calls=sum(calls))
            for field in ("baseline", "edits", "altered", "beneficial", "harmful",
                          "saved_calls", "extra_calls", "longest", "oracle"):
                out[field] = sum(values(p, field))
            for name, ref in (("start", values("fixed")), ("length", values("length")),
                              ("chain", [x.limits["chain"] for x in order])):
                out.update({name+"_"+k: v for k, v in paired(ref, calls, weights).items()})
            yield out


def analyze(model, cap, rows, *, split=None):
    """Summarize all math folds or a single predefined training and validation split."""
    if split is None:
        partitions, testing = folds(rows), rows
    else:
        partitions, testing = [split], split[1]
    details = [r for a, b in partitions for r in trial(a, b, cap)]
    summary = list(compare(details, testing))
    bounds = [dict(prompt=x.key, stratum=x.stratum, **x.limits) for x in testing]
    choice = Counter(x["ranking"] for x in details if x["selected"] and x["policy"] == "fixed")
    print("PROPOSALS", model, cap, len(testing), dict(choice), flush=True)
    meta = dict(model=model, horizon=cap)
    return [[dict(**meta, **x) for x in rs] for rs in (details, summary, bounds)]


def save(out: Path, results, receipt):
    files = {}
    for number, name in enumerate(("policies.csv", "comparisons.csv", "limits.csv")):
        path = out/name
        rows = [r for group in results for r in group[number]]
        with path.open("x") as f:
            f.write(export(rows))
        files[name] = dict(sha256=sha_file(path), count=len(rows))
    write_json(out/"complete.json", dict(receipt=receipt, files=files))
