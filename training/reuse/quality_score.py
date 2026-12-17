"""Keep historical, fresh-prefix and naturally reached token decisions distinct."""
from __future__ import annotations

from collections import defaultdict
from statistics import median

from ..candidate_retention import write_json
from .artifacts import digest, read
from .math_panel import grade, verified
from .native_engine import sgl_options
from .native_panel import PLUGIN, question_block, validate_ids
from .native_score import same_card
from .paired import export
from .quality_cases import NATIVE, intervention, study
from .quality_path import exact
from .summarize import checked_lines


def evidence(folder, data):
    baseline = None
    native = None
    rows = {}
    count = len(data["cases"])
    for method in ("controlled", *NATIVE):
        dest = folder/method
        record = read(dest/"complete.json")
        info = record["identity"]
        if (info["method"] != method or info["requests"] != digest(data)
                or info["target"] != data["paths"]["target"].split("/")[-1]):
            raise ValueError("Unexpected system or cases")
        if baseline is None:
            baseline = info
        same_card(info, baseline)
        if method in NATIVE:
            build = (info["packages"], info["kernel_sha"], info["plugin"])
            config = sgl_options(method.split("/")[1], data["paths"])
            if info["options"] != config or info["plugin"] != PLUGIN or native and native != build:
                raise ValueError("Changed native engine")
            native = build
        lines = checked_lines(dest/"evidence.jsonl", record["sha256"])
        if [x["case"] for x in lines] != list(range(count))*(2 if method == "controlled" else 1):
            raise ValueError("Omitted or reordered prefix")
        rows[method] = lines[:count]
        if method == "controlled":
            rows["fp32"] = [r["fp32"] for r in lines[count:]]
    return rows, baseline


def decisions(rows, index):
    local = rows["controlled"][index]
    result = {"ordered-serial": local["controlled"]["serial"], "ordered-tree": local["controlled"]["tree"],
              "transformers-full": local["transformers"]["fresh"],
              "transformers-cached": local["transformers"]["cached"], "fp32-full": rows["fp32"][index]}
    for method in NATIVE:
        row = rows[method][index]
        result[method+"-fresh"] = row["fresh"]
        # A native decode decision is comparable only on the same token history.
        if row["cached"] is not None and row["repeat"]["unchanged"]:
            result[method+"-natural"] = row["cached"]
    return result


def forced(data, rows, i, grading):
    case = data["cases"][i]
    by_method = {**rows["controlled"][i]["forced"], **{k: rows[k][i]["forced"] for k in NATIVE}}
    expected = {str(t) for t in intervention(case)}
    if set(by_method) != {"tree", "serial", "transformers", *NATIVE}:
        raise ValueError("Unexpected forced continuation comparison")
    results = []
    for method, by_token in by_method.items():
        if set(by_token) != expected:
            raise ValueError("Incomplete forced continuations")
        for token, answer in by_token.items():
            n = len(case["history"])
            validate_ids(answer, data["cap"], data["eos"])
            if answer[:n] != case["history"] or answer[n] != int(token) or len(answer) <= n+1:
                raise ValueError("Changed forced prefix or empty continuation")
            results.append(dict(method=method, case=i, token=int(token), question=case["question"],
                                offset=case["offset"], outcome=grading(case["index"], answer),
                                length=len(answer), digest=digest(answer)))
    return results, by_method["tree"] == by_method["serial"]


def score(args):
    from transformers import AutoTokenizer
    data = read(args.out/"cases.json")
    if data != study(args):
        raise ValueError("Changed cases")
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), 24)
    if [x.ids for x in items] != data["inputs"]:
        raise ValueError("Incorrect grading order")
    def grading(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold)
    rows, info = evidence(args.out, data)
    check, probes, completions = [], [], []
    groups = defaultdict(list)
    for i, case in enumerate(data["cases"]):
        record = rows["controlled"][i]["controlled"]
        outcomes, stable = forced(data, rows, i, grading)
        completions.extend(outcomes)
        check.append(dict(case=i, exact=exact(record), forced_exact=stable,
                          tokens=record["length"], kv=record["cache_equal"], logits=record["logits_equal"],
                          final_rows=record["linear_rows_equal"], sibling=record["unchanged_after_sibling_edit"],
                          altered=record["altered_tokens"]))
        for method, decision in decisions(rows, i).items():
            token = decision["chosen"]
            probes.append(dict(case=i, method=method, question=case["question"], offset=case["offset"],
                               kind=case["kind"], winner=token, gap=decision["gap"],
                               in_original_choices=int(token in case["reached"].values()),
                               agrees_fp32=int(token == rows["fp32"][i]["chosen"])))
            groups[method, case["kind"]].append(probes[-1])
    totals = []
    for (method, kind), entries in groups.items():
        totals.append(dict(method=method, kind=kind, decisions=len(entries),
                           questions=len({x["question"] for x in entries}),
                           ties=sum(x["gap"] == 0 for x in entries), median_gap=median(x["gap"] for x in entries),
                           max_gap=max(x["gap"] for x in entries), agrees_fp32=sum(x["agrees_fp32"] for x in entries)))
    native = {}
    for k in NATIVE:
        repeat = {case["index"]: row["repeat"] for case, row in zip(data["cases"], rows[k], strict=True)}
        native[k] = {t: sum(x[t] for x in repeat.values()) for t in ("reproduced", "unchanged")}
    for name, table in (("totals", totals), ("checks", check), ("forced", completions), ("scores", probes)):
        (args.out/(name+".csv")).write_text(export(table))
    passed = all(x["exact"] and x["forced_exact"] for x in check)
    write_json(args.out/"score.json", dict(identity=info, controlled_pass=passed, native=native))
    if not passed:
        raise ValueError("Inspect the failed controlled equivalence checks")
