"""Audit the CPU diagnostics and export score gaps without token IDs."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from ..candidate_retention import sha_file
from .artifacts import digest, read
from .forced_choice import WIDTH
from .fork_gpu import analyze
from .paired import export
from .prompt_width import EVIDENCE, common
from .quality_cases import first

PILOT = "c25d9d7b8a1ea950d848848b244fbd310040207930eb7387ee8b19399e21487f"
CASES = dict(fork=28, preceding=28, identical=5)


def verified(folder, expected, field):
    receipt = read(folder/"complete.json")
    path = folder/"evidence.jsonl"
    if receipt[field] != expected or sha_file(path) != expected:
        raise ValueError("Unexpected intervention evidence")
    return receipt, [json.loads(s) for s in path.read_text().splitlines()]


def positions(rows):
    inputs = [x for x in rows if "kind" in x]
    fp = {x["i"]: x["fp32"] for x in rows if "fp32" in x}
    if (len(rows) != 130 or Counter(x["kind"] for x in inputs) != CASES
            or [x["i"] for x in inputs] != list(range(61)) or set(fp) != set(range(61))):
        raise ValueError("Missing position or precision")
    for r in inputs:
        i, bf = r["i"], r["bf16"]
        a, b, f = bf["fresh"], bf["cached"], fp[i]
        yield dict(question=r["question"], position=r["length"]+1, role=r["kind"],
                   natural=int(bf["natural"]), full_gap=a["gap"], incremental_gap=b["gap"],
                   upcast_gap=f["gap"], grouping_changed=int(a["chosen"] != b["chosen"]),
                   upcast_vs_full=int(f["chosen"] != a["chosen"]),
                   upcast_vs_incremental=int(f["chosen"] != b["chosen"]))


def conditions(folder, prior):
    receipt, rows = verified(folder, EVIDENCE, "sha256")
    if analyze(rows, cpu=True) != receipt["contrasts"]:
        raise ValueError("Changed schedule comparisons")
    common(rows)
    lookup = {(x["i"], x["token"], x["fresh"]): x for x in prior["forced"]}
    grouped = {(x["prefix"], x["forced"]): x for x in rows if x["schedule"] == "incremental"}
    for x in rows:
        k, t, s = x["prefix"], x["forced"], x["schedule"]
        if s != "split":
            earlier = lookup[x["case"], t, s == "together"]
            if digest(x["completion"]) != earlier["ids"] or x["status"] != earlier["status"]:
                raise ValueError("An original response changed")
        a = grouped[k, t]["completion"]
        b = x["completion"]
        j = first(a, b)
        name = "sglang-target" if t in (369, 702) else "team-serial" if k == 13 else "sglang-dspine"
        yield dict(position=k+1, source=name, schedule=s, tokens=len(b), status=x["status"],
                   first_change_from_incremental=j+1 if a != b else "",
                   changed_grade=int(x["status"] != grouped[k, t]["status"]))


def margin(result, a, b):
    if set(result["ids"][:2]) != {a, b} or result["chosen"] not in (a, b):
        raise ValueError("The two leading tokens changed")
    return (result["gap"] if result["chosen"] == a else -result["gap"]) or 0.0


def readouts(folder, prompts):
    path = folder/"complete.json"
    if sha_file(path) != WIDTH:
        raise ValueError("Expected the verified width experiment")
    info = read(path)
    if not info["content_control"] or info["identity"]["prior"] != EVIDENCE:
        raise ValueError("The prompt content check failed")
    _, records = verified(prompts, EVIDENCE, "sha256")
    supplied, top = common(records)
    if info["decision"] != 47 or info["given"] != digest(supplied):
        raise ValueError("The supplied tokens changed")
    a, b = top["incremental"]["chosen"], top["split"]["chosen"]
    for name, r in sorted(info["scores"].items()):
        source, mode = name.split("/")
        yield dict(prompt_width=76 if source == "plain" else 89, appended=source, history=mode,
                   incremental_choice=int(r["original"]["chosen"] == a),
                   ordinary_margin=margin(r["original"], a, b),
                   fp32_head_margin=margin(r["fp32_head"], a, b),
                   rerounded_margin=margin(r["rounded"], a, b))


def summarize(rows):
    if Counter(r["role"] for r in rows) != CASES or len(
            {(r["question"], int(r["position"])) for r in rows}) != 61:
        raise ValueError("Changed comparison set")
    for role in CASES:
        data = [r for r in rows if r["role"] == role]
        tied = [min(float(r["full_gap"]), float(r["incremental_gap"])) == 0 for r in data]
        changes = [int(r["grouping_changed"]) for r in data]
        yield dict(role=role, total=len(data), natural=sum(int(r["natural"]) for r in data),
                   changed=sum(changes), ties=sum(tied),
                   tied_changes=sum(x*y for x, y in zip(tied, changes, strict=True)),
                   changed_natural=sum(int(x["natural"])*int(x["grouping_changed"]) for x in data),
                   changed_upcast=sum(int(x["upcast_vs_full"]) for x in data),
                   minimum=min(float(r["upcast_gap"]) for r in data),
                   maximum=max(float(r["upcast_gap"]) for r in data))


CHOICES = "5505c50b792acd622d5b59a1915d81b6ba8c7c913510baa7d2b6f80f720104d1"
WORDS = {27118: "Jeremy", 566: "he", 702: "has", 1030: "had"}


def interventions(folder, previous):
    """Verify shared histories, natural continuations and forced decisions."""
    from .forced_choice import summarize as contrast
    receipt, rows = verified(folder, CHOICES, "sha256")
    env = receipt["identity"]
    if (env["width"] != WIDTH or env["previous"] != EVIDENCE or env["job"] != "14455926"
            or receipt["results"] != contrast(rows)):
        raise ValueError("Inconsistent crossed token choices")
    _, prior = verified(previous, EVIDENCE, "sha256")
    prefix, scores = common(prior)
    late = [x["completion"][:70] for x in prior if x["prefix"] == 70]
    if not late or any(y != late[0] or y[:46] != prefix or y[46] != 566 for y in late):
        raise ValueError("The late control did not follow the specified branch")
    for r in rows:
        j, t, path = r["position"], r["forced"], r["completion"]
        history = prefix if j == 47 else late[0]
        if (path[:j-1] != history or path[j-1] != t or r["prefix"] != digest(history)
                or j == 47 and r["scores"] != scores[r["schedule"]]):
            raise ValueError("A supplied history or original prediction changed")
        chosen = r["scores"]["chosen"]
        if t == chosen:
            source = 369 if j == 47 else t
            ref, = [x for x in prior if x["forced"] == source and x["schedule"] == r["schedule"]]
            if path != ref["completion"] or r["status"] != ref["status"]:
                raise ValueError("An unmodified continuation changed")
        same, = [x for x in rows if x["forced"] == t and x["schedule"] != r["schedule"]]
        other = same["completion"]
        yield dict(question=4187, position=j, schedule=r["schedule"], preferred=WORDS[chosen],
                   gap=r["scores"]["gap"], forced=WORDS[t], tokens=len(path), status=r["status"],
                   next_difference=first(path, other)+1 if path != other else "")


def main():
    import argparse
    p = argparse.ArgumentParser()
    for k in ("pilot", "schedules", "width", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--choices", type=Path)
    args = p.parse_args()
    prior, rows = verified(args.pilot, PILOT, "evidence")
    probes = list(positions(rows))
    print(export(list(summarize(probes))), end="")
    tables = [("positions-14455359", probes), ("schedules-14455737", conditions(args.schedules, prior)),
              ("readout-14455870", readouts(args.width, args.schedules))]
    if args.choices:
        tables.append(("choices-14455926", interventions(args.choices, args.schedules)))
    for name, data in tables:
        with (args.out/("qwen-cpu-"+name+".csv")).open("x") as f:
            f.write(export(list(data)))


if __name__ == "__main__":
    main()
