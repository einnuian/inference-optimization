"""Score queue timings, return endpoints, answer equivalence and completion quality."""
from __future__ import annotations

from pathlib import Path
import statistics

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .math_panel import grade, verified
from .native_panel import MIXED, engines, question_block, schedule
from .native_score import same_card, validate_run, validate_schedule
from .paired import export
from .paired_parity import validate
from .paired_score import contrast, evidence, totals
from . import slot_decode, slot_graph, slot_parity
from .stream_benchmark import NATIVE, controls, indices, panel, record, sequence, verify_warm, warm_queue
from .stream_probe import verify
from .summarize import checked_lines


def validate_timing(data, key, row):
    if row != record(data, key, row["seconds"], row["ids"], row["details"], row["finishes"]):
        raise ValueError("Unexpected prompt, timing key, endpoint or method")
    family, policy = key[-1].split("/")
    if family in ("transformers", "sglang"):
        evidence(row, data)
        return
    detail = row["details"]
    if family == "slots":
        if data.get("grouped"):
            from .stream_benchmark import GROUP_RULES
            policy = GROUP_RULES[policy]
        slot_decode.verify(row["ids"], detail, policy, data["cap"], data["eos"])
    else:
        verify(row["ids"], detail, data["cap"], data["eos"], policy, family == "refill")
    # A completion after round t must precede any completion after round t+1.
    # A new prompt can also finish during prefill at the same round count.
    clock = sorted((t+len(s), f) for (_, t), s, f in
                   zip(detail["starts"], detail["steps"], row["finishes"], strict=True))
    if any(x[1] > y[1] for x, y in zip(clock, clock[1:])):
        raise ValueError("Completion clock contradicts the verified rounds")


def collect(folder, data):
    profile = data["profile"]
    limit = data["active_limit"]
    methods = controls(data)
    if (profile not in ("width", "dspine-width") or data.get("mirrored", False) != (profile == "dspine-width")
            or data["count"] not in (8, MIXED) or data["controls"] != list(methods)
            or data["admission"] != "ready"
            or data["orders"] != ["forward", "reverse"]):
        raise ValueError("Changed capacity, panel or timing schedule")
    records = {k: {} for k in (*methods, *engines(profile))}
    timeline, runs = {}, []
    for method, phase in schedule(profile):
        path = folder/method
        if phase is not None:
            path = path/f"phase-{phase}"
        receipt = read(path/"complete.json")
        info, checks = receipt["identity"], read(path/"checks.json")
        if (sha_file(path/"checks.json") != receipt["checks"] or info["method"] != method
                or info["phase"] != phase or info["requests"] != digest(data)
                or info["target"] != Path(data["paths"]["target"]).name):
            raise ValueError("Unexpected checks, process, inputs or target")
        if runs:
            same_card(runs[0], info)
        if method == "controlled":
            if info["weights"] != {"dspine": Path(data["paths"]["dspine"]).name}:
                raise ValueError("Unexpected drafter")
            verify_warm(checks, limit, grouped=data.get("grouped", False))
            if data.get("grouped"):
                from .group_graph import validate as check_group
                check_group(info["projections"])
            if limit == 4:
                slot_parity.validate(info["arithmetic"], fixed=True)
                slot_graph.validate(info["layouts"])
            else:
                validate(info["arithmetic"])
        else:
            warm = warm_queue(data["warm"], limit) if limit == 4 else data["warm"]
            validate_run(data, method, info, checks, two_slots=limit == 2, warm=warm)
            if any(prev[k] != info[k] for prev in runs if prev["phase"] is not None
                   for k in ("kernel_sha", "plugin", "packages", "torch", "cuda")):
                raise ValueError("Native versions changed between processes")
        timeline[method, phase] = info["begin_ns"], info["end_ns"]
        runs.append(info)
        rows = checked_lines(path/"timing.jsonl", receipt["sha256"])
        for key, row in zip(sequence(data, method, phase), rows, strict=True):
            validate_timing(data, key, row)
            target = records[key[-1]]
            if key[:2] in target:
                raise ValueError("Duplicate stream")
            target[key[:2]] = row
    validate_schedule(profile, timeline)
    return records, runs


def summarize(records, data, grading):
    """One time per complete queue. Count all costs before dividing by correct answers."""
    n = data["count"]
    limit = data["active_limit"]
    if ((grading is None) != (n == MIXED) or set(records) != set(controls(data)) | set(engines(data["profile"]))):
        raise ValueError("Unexpected grading or missing baselines")
    keys = [(i, d) for i in (0, 1) for d in ("forward", "reverse")]
    per_method, queues, answers, comparisons = [], [], [], []
    aligned = {}
    for method, values in records.items():
        if set(values) != set(keys):
            raise ValueError("Expected both orders in both repeats")
        batches = []
        for key in keys:
            rep, direction = key
            row = values[key]
            order = indices(n, direction)
            grades = [grading(i, ids) if grading else "ungraded"
                      for i, ids in zip(order, row["ids"], strict=True)]
            detail = row["details"].get("summary", {})
            seconds = row["seconds"]
            item = dict(key=key, seconds=seconds, grades=grades, tokens=sum(map(len, row["ids"])),
                        outputs=list(map(digest, row["ids"])))
            batches.append(item)
            header = dict(method=method, repeat=rep, direction=direction)
            queues.append(dict(**header, order=row["offset"], seconds=seconds, tokens=item["tokens"],
                               correct=grades.count("correct") if grading else "",
                               calls=detail.get("calls", ""), shared=detail.get("shared", ""),
                               solo=detail.get("solo", ""), endpoint=row["endpoint"],
                               mean_finish=statistics.mean(row["finishes"])))
            if limit == 4:
                extra = {k: detail.get(k, "") for k in ("checks", "drafts", "rows")}
                extra.update({f"active_{k+1}": v for k, v in enumerate(detail.get("occupancy", [""]*4))})
                queues[-1].update(extra)
            for j, i in enumerate(order):
                answers.append(dict(**header, arrival=j+1, case=i+1, tokens=len(row["ids"][j]),
                                    grade=grades[j], output_sha256=item["outputs"][j],
                                    endpoint=row["endpoint"], finish=row["finishes"][j]))
        aligned[method] = batches
        stats = totals(batches)
        if not grading:
            for k in ("correct", "capped", "wrong", "unscorable"):
                stats[k] = ""
        per_method.append(dict(method=method, **stats, endpoint=values[keys[0]]["endpoint"],
                               mean_finish=statistics.mean(t for r in values.values() for t in r["finishes"])))
    for name, batches in aligned.items():
        mode, key = name.split("/")
        # All four-slot queue arms share baselines. Additional comparisons
        # vary only width, number of active requests or allocation at the tail.
        if limit == 4:
            refs = ["transformers/four", "slots/serial4", "slots/chain4", *NATIVE]
            if mode == "slots":
                refs += ["slots/"+k for k in ("tree4", "separate", "individual", "one63", "two31", "two15", "four15")]
        else:
            refs = ["transformers/pairs", "refill/serial", "refill/chain", *NATIVE]
        if mode == "refill":
            refs += ["pairs/"+key]
        if key == "expand" and mode in ("refill", "pairs"):
            refs += [mode+"/clipped", mode+"/depth31"]
        for ref in dict.fromkeys(refs):
            if ref not in aligned or ref == name:
                continue
            for subset in ("all", "forward", "reverse", "repeat-0", "repeat-1"):
                def keep(entries):
                    return [r for r in entries if subset in ("all", r["key"][1], f"repeat-{r['key'][0]}")]
                comparisons.append(dict(method=name, reference=ref, subset=subset,
                                         **contrast(keep(batches), keep(aligned[ref]))))
    return per_method, comparisons, queues, answers


def score(args):
    data = read(args.out/"requests.json")
    if data != panel(args.root, args.study, data["count"], data["profile"], data.get("mirrored", False),
                     limit=data["active_limit"], grouped=data.get("grouped", False)):
        raise ValueError("Changed questions, prompts or active capacity")
    records, runs = collect(args.out, data)
    grading = None
    if data["count"] != MIXED:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True,
                                            trust_remote_code=False)
        items = question_block(verified(args.root, tok, args.study), data["count"])
        if [x.ids for x in items] != data["inputs"]:
            raise ValueError("Changed grading questions")

        def grading(i, ids):
            return grade(tok, ids, data["eos"], items[i].gold, data["cap"])

    scores = {}
    names = ("totals.csv", "comparisons.csv", "queues.csv", "answers.csv")
    for file, rows in zip(names, summarize(records, data, grading), strict=True):
        dest = args.out/file
        dest.write_text(export(rows))
        scores[file] = sha_file(dest)
    write_json(args.out/"scored.json", dict(runs=runs, scores=scores))
    print("SCORED", len(records), "methods, four complete queues per method", flush=True)
