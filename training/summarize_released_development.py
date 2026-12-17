"""Require completed method-matched AR, draft, and diagnostic development measurements."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .acquire_released import write_record
from .released_development import CAP, METHODS, PANEL_SHA, read_panel, sha


def load_cell(folder, stage, repeat, method, arm):
    folder=folder/f"{stage}-{repeat}-{method}-{arm}"
    manifest=json.loads((folder/"cell.json").read_text())
    row_path=folder/"rows.jsonl"
    ident=manifest["identity"]
    if ((ident["stage"],ident["repeat"],ident["method"],ident["arm"])!=(stage,repeat,method,arm)
            or ident["panel_sha256"]!=PANEL_SHA or ident["cap"]!=CAP
            or manifest["rows_sha256"]!=sha(row_path)):
        raise ValueError(f"Invalid cell identity or changed rows: {folder}")
    rows=[json.loads(line) for line in row_path.read_text().splitlines()]
    expected=read_panel()
    if [(r["id"],r["source"]) for r in rows]!=[(r["id"],r["source"]) for r in expected] or len(rows)!=manifest["count"]:
        raise ValueError(f"Partial or reordered cell: {folder}")
    return ident,rows,sha(folder/"cell.json")


def summary(folder):
    results={}
    for method in METHODS:
        diagnostic,audited,digest=load_cell(folder,"audit",0,method,"draft")
        identity_keys=("target","model","panel_sha256","gate_sha256","source_sha256","versions","cap","eos","backend","gpu")
        shared={k:diagnostic[k] for k in identity_keys}
        cells=[digest]
        stats=defaultdict(Counter)
        rep=[]
        for repeat in range(3):
            times=Counter()
            arms={}
            for arm in ("ar","draft"):
                ident,rows,digest=load_cell(folder,"timed",repeat,method,arm)
                if {k:ident[k] for k in identity_keys}!=shared:
                    raise ValueError(f"Different measured model or runtime for {method}")
                cells.append(digest)
                arms[arm]=ident
                for row,trace in zip(rows,audited):
                    if row["prompt_ids"]!=trace["prompt_ids"] or row["completion_ids"]!=trace["completion_ids"]:
                        raise ValueError(f"Greedy token mismatch in {method}/{arm}/{repeat}/{row['id']}")
                    seconds=row["request_seconds"]
                    if not 0 < seconds < float("inf"):
                        raise ValueError("Invalid synchronized request time")
                    counts=trace["accounting"]["totals"]
                    tokens=len(row["completion_ids"])
                    if (counts["emitted"]!=tokens or tokens!=sum(counts[k] for k in (
                        "target_only_tokens","accepted_emitted","correction_emitted","bonus_emitted"))):
                        raise ValueError("Draft trace does not account for every returned token")
                    times[arm] += seconds
                    for group in ("all",row["source"]):
                        values=stats[group]
                        values[arm+"_seconds"]+=seconds
                        if arm=="draft":
                            values["timed_request_repetitions"]+=1
                            values["timed_tokens"]+=tokens
                            if repeat==0:
                                values.update(counts)
                                values["distinct_prompts"]+=1
            if (arms["ar"]["node"],arms["ar"]["gpu_uuid"])!=(arms["draft"]["node"],arms["draft"]["gpu_uuid"]):
                raise ValueError("Paired AR and draft timings require the same physical H100")
            rep.append({"repeat":repeat,"node":arms["ar"]["node"],"gpu_uuid":arms["ar"]["gpu_uuid"],
                        "ar_seconds":times["ar"],"draft_seconds":times["draft"],
                        "ar_over_draft":times["ar"]/times["draft"]})
        for values in stats.values():
            values["speedup_over_own_ar"]=values["ar_seconds"]/values["draft_seconds"]
            values["draft_tokens_per_second"]=values["timed_tokens"]/values["draft_seconds"]
            values["ar_tokens_per_second"]=values["timed_tokens"]/values["ar_seconds"]
            if values["submitted"]:
                values["accepted_emitted_per_submitted"]=values["accepted_emitted"]/values["submitted"]
        results[method]={"identity":shared,"cell_sha256":cells,"repeats":rep,"by_source":dict(stats)}
    return {"scope":"Greedy development measurements. Counts cover one audited run per prompt; timings cover three warmed repetitions.",
            "methods":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    dest=args.output/"summary.json"
    dest.unlink(missing_ok=True)
    write_record(dest,summary(args.output))


if __name__=="__main__":
    main()
