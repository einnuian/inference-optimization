"""Score two answers per timed group and check which gains preserve the work."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .math_panel import grade, verified
from .native_engine import sgl_usage
from .native_panel import engines, question_block, schedule
from .native_score import same_card, validate_run, validate_schedule
from .paired import export
from .paired_latency import aggregate, endpoints
from .paired_benchmark import ARMS, PROFILES, group_record, panel, sequence, verify_warm
from .paired_probe import POLICIES, summarize
from .summarize import checked_lines


def evidence(row, data):
    """Derive all advancement counts from the four fields retained at decode."""
    family, key = row["method"].split("/")
    details = row["details"]
    if family == "transformers":
        if details:
            raise ValueError("Unexpected Transformers counters")
        return
    if family == "sglang":
        for output, counts in zip(row["ids"], details["usage"], strict=True):
            meta = dict(spec_verify_ct=counts["rounds"], spec_num_proposed_drafts=counts["proposed"],
                        spec_num_correct_drafts=counts["accepted"])
            if sgl_usage(meta, len(output), key) != counts:
                raise ValueError("Native accounting changed")
        return
    if family == "successive":
        for ids, rounds, accepted in zip(row["ids"], details["rounds"], details["accepted"], strict=True):
            max_hits = {"serial": 0, "chain": 15, "depth31": 31}[key]
            if (type(rounds) is not int or type(accepted) is not int or not 0 <= rounds <= len(ids)-1
                    or not 0 <= accepted <= rounds*max_hits or not len(ids)-1 <= rounds+accepted <= len(ids)):
                raise ValueError("Invalid single-request checks")
        return
    steps = details["steps"]
    if any(len(s) != 4 or any(type(x) is not int for x in s) for stages in steps for s in stages):
        raise ValueError("Expected four counters per verification")
    pairs = list(zip(row["ids"], steps, strict=True))
    stats = details["stats"]
    if stats != summarize(pairs, stats["calls"], data["cap"], data["eos"], key, family == "joint"):
        raise ValueError("Inconsistent verifier trace")


def process(path, data, method, phase, timeline):
    receipt = read(path/"complete.json")
    info, checks = receipt["identity"], read(path/"checks.json")
    if (sha_file(path/"checks.json") != receipt["checks"] or info["method"] != method
            or info["phase"] != phase or info["requests"] != digest(data)
            or info["target"] != Path(data["paths"]["target"]).name):
        raise ValueError("Unexpected warmup, phase or target")
    if method == "controlled":
        if info["weights"] != {"dspine": Path(data["paths"]["dspine"]).name}:
            raise ValueError("Unexpected draft weights")
        from .paired_parity import validate
        validate(info["arithmetic"])
        verify_warm(checks)
    else:
        validate_run(data, method, info, checks)
    timeline[method, phase] = info["begin_ns"], info["end_ns"]
    rows = checked_lines(path/"timing.jsonl", receipt["sha256"])
    for key, row in zip(sequence(data, method, phase), rows, strict=True):
        primary = {k: v for k, v in row.items() if k != "observed"}
        if primary != group_record(data, key, row["seconds"], row["ids"], row["details"]):
            raise ValueError("Missing or mismatched request, order or method")
        evidence(row, data)
        endpoints(row, data, evidence)
    return info, rows


def collect(folder, data):
    profile = data["profile"]
    if (profile not in PROFILES or data["controls"] != list(ARMS)
            or data.get("mirrored", False) != (profile == "dspine-width")
            or data["pairs"] != [[i, i+1] for i in range(0, data["count"], 2)]):
        raise ValueError("Unexpected group pairing or procedure")
    records = {k: {} for k in (*ARMS, *engines(profile))}
    timeline, runs = {}, []
    for method, phase in schedule(profile):
        path = folder/method
        if phase is not None:
            path = path/f"phase-{phase}"
        info, rows = process(path, data, method, phase, timeline)
        if runs:
            same_card(runs[0], info)
        if phase is not None:
            for prev in runs:
                if prev["phase"] is None:
                    continue
                for k in ("kernel_sha", "plugin", "packages", "torch", "cuda"):
                    if prev[k] != info[k]:
                        raise ValueError("Different native environments")
        runs.append(info)
        for row in rows:
            key = row["repeat"], row["group"]
            store = records[row["method"]]
            if key in store:
                raise ValueError("Duplicate time for this group")
            store[key] = row
    validate_schedule(profile, timeline)
    return records, runs


def totals(rows):
    sec = sum(x["seconds"] for x in rows)
    tokens = sum(x["tokens"] for x in rows)
    outcome = Counter(k for x in rows for k in x["grades"])
    n = outcome["correct"]
    return dict(timed_groups=len(rows), answers=sum(len(x["grades"]) for x in rows), seconds=sec, tokens=tokens,
                tokens_s=tokens/sec, gpu_s_per_1000=1000*sec/tokens,
                correct=n, capped=outcome["capped"], wrong=outcome["wrong"],
                unscorable=outcome["no_box"]+outcome["invalid_box"],
                gpu_s_per_correct=sec/n if n else "")


def contrast(rows, reference):
    a, b = totals(rows), totals(reference)
    if [x["key"] for x in rows] != [x["key"] for x in reference]:
        raise ValueError("Need matching pairs and repeats")
    ratio = a["tokens_s"]/b["tokens_s"]
    c, d = a["gpu_s_per_correct"], b["gpu_s_per_correct"]
    exact = all(x["outputs"] == y["outputs"] for x, y in zip(rows, reference, strict=True))
    return dict(throughput_ratio=ratio, exact_output_speedup=b["seconds"]/a["seconds"] if exact else "",
                token_saving=1-1/ratio, correct_saving=1-c/d if c and d else "",
                identical_answers=sum(i == j for x, y in zip(rows, reference)
                                      for i, j in zip(x["outputs"], y["outputs"])),
                identical_groups=sum(x["outputs"] == y["outputs"] for x, y in zip(rows, reference)))


def summarize_runs(records, data, grading):
    """Keep both repeats and both requests together when omitting a group."""
    groups = range(len(data["pairs"]))
    keys = [(rep, i) for rep in (0, 1) for i in groups]
    metrics, scores, comparisons, ledger = {}, [], [], []
    for name, table in records.items():
        if set(table) != set(keys):
            raise ValueError("Missing repeat or incomplete group coverage")
        rows = []
        first = len(ledger)
        for key in keys:
            rep, i = key
            row = table[key]
            outputs = row["ids"]
            grades = [grading(index, ids) for index, ids in zip(data["pairs"][i], outputs, strict=True)]
            steps = row["details"].get("steps")
            point = dict(key=key, seconds=row["seconds"], tokens=sum(map(len, outputs)), grades=grades,
                         outputs=list(map(digest, outputs)), steps=steps)
            rows.append(point)
            stats = row["details"].get("stats", {})
            ready = endpoints(row, data, evidence)
            if ready:
                delivered = row.get("observed", row)["ids"]
                answers = [grading(j, ids) for j, ids in zip(data["pairs"][i], delivered, strict=True)]
                ready.update(delivered_grade_a=answers[0], delivered_grade_b=answers[1],
                             delivered_tokens_a=len(delivered[0]), delivered_tokens_b=len(delivered[1]))
            ledger.append(dict(method=name, repeat=rep, group=i, seconds=row["seconds"],
                               tokens_a=len(outputs[0]), tokens_b=len(outputs[1]),
                               grade_a=grades[0], grade_b=grades[1], calls=stats.get("calls", ""),
                               overlap=stats.get("overlap", ""), **ready))
        metrics[name] = rows
        repeated = sum(table[0, i]["ids"] == table[1, i]["ids"] for i in groups)
        calls = [row["details"]["stats"]["calls"] for row in table.values() if "stats" in row["details"]]
        scores.append(dict(method=name, **totals(rows), repeat_groups=repeated,
                           calls=sum(calls) if calls else ""))
        if data.get("latency"):
            scores[-1].update(aggregate(ledger[first:]))
    for name, rows in metrics.items():
        refs = ["successive/serial", "successive/chain", "successive/depth31", "transformers/batch",
                "joint/serial", "joint/chain", "joint/depth15", "joint/depth23",
                "joint/depth31", "joint/clipped", *engines(data["profile"])]
        family, policy = name.split("/")
        primary = "separate/"+policy if family == "joint" and policy in POLICIES else None
        if primary:
            refs.append(primary)
        for base in refs:
            if base == name:
                continue
            reference = metrics[base]
            def subset(drop=None, rep=None):
                def keep(x):
                    return x["key"][1] != drop and (rep is None or x["key"][0] == rep)
                return contrast(list(filter(keep, rows)), list(filter(keep, reference)))["throughput_ratio"]
            sensitivity = [subset(i) for i in groups]
            result = contrast(rows, reference)
            matched = (all(x["steps"] == y["steps"] and x["outputs"] == y["outputs"]
                           for x, y in zip(rows, reference)) if base == primary else "")
            comparisons.append(dict(method=name, reference=base, **result,
                                    same_advances=matched, throughput_ratio_first=subset(rep=0),
                                    throughput_ratio_second=subset(rep=1),
                                    throughput_ratio_omit_min=min(sensitivity),
                                    throughput_ratio_omit_max=max(sensitivity)))
    return scores, comparisons, ledger


def score(args):
    from transformers import AutoTokenizer
    data = read(args.out/"requests.json")
    if data != panel(args.root, args.study, data["count"], data["profile"], data.get("mirrored", False)):
        raise ValueError("Different input panel")
    records, runs = collect(args.out, data)
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True,
                                        trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])
    if [v.ids for v in items] != data["inputs"]:
        raise ValueError("Grading questions differ from timed questions")

    def grading(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold)

    results = summarize_runs(records, data, grading)
    scores = {}
    for file, values in zip(("totals.csv", "comparisons.csv", "groups.csv"), results, strict=True):
        path = args.out/file
        path.write_text(export(values))
        scores[file] = sha_file(path)
    write_json(args.out/"scored.json", dict(runs=runs, scores=scores))
    print("SCORED", len(records), "methods", len(results[2]), "group timings", flush=True)
