"""Select a B study checkpoint from paired greedy and stochastic validation cycles."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from .candidate_retention import sha_file, write_json
from .study_candidates import required_selection_steps


LAWS = ("greedy","stochastic")
PHASES = ("F","R1","R2","R3")


def read(path):
    return json.loads(path.read_text())


def registry(run):
    signature = read(run / "run-signature.json")
    saved = read(run / "study-candidates.json")
    computed = hashlib.sha256(json.dumps(signature,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if (saved["signature_sha256"] != computed or not saved["study_complete"] or
            saved["completed_steps"] != saved["total_steps"] or signature["purpose"] != "study"):
        raise ValueError("Checkpoint selection requires a complete study registry and its original signature")
    if signature["joint_steps"] < 1 or saved["total_steps"] != signature["warmup_steps"] + signature["joint_steps"]:
        raise ValueError("The study must include its complete joint phase")
    eligible = {}
    for candidate in sorted(saved["candidates"].values(),key=lambda v:v["step"]):
        step = candidate["step"]
        if step <= signature["warmup_steps"]:
            continue
        path = run / "study-candidates" / f"step-{step}.pt"
        if (path != run / candidate["path"] or sha_file(path) != candidate["sha256"] or
                not 0 < step <= saved["total_steps"]):
            raise ValueError("A registered study candidate differs from its recorded weight identity")
        eligible[f"step-{step}"] = candidate
    missing = required_selection_steps(signature) - {candidate["step"] for candidate in eligible.values()}
    if missing:
        raise ValueError(f"Missing required selection checkpoints: {sorted(missing)}")
    return signature, eligible


def checked_panel(directories, signature, candidates, selection, required_laws=LAWS, *, row_match=None, curricula=None, comparison="curriculum"):
    from .measure_reserve_candidates import selected_inputs
    from .regenerated_rows import RegeneratedRows
    rows = RegeneratedRows(selection,split="validation_selection",revision=signature["teacher_revision"])
    data, evidence, shared = {}, {}, None
    try:
        if rows.sha256 != signature["validation_sha256"]:
            raise ValueError("The selection export differs from the training signature")
        for folder in directories:
            runfile, rawfile, summaryfile = (folder/name for name in ("run.json","cycles.jsonl","summary.json"))
            run, summary = read(runfile),read(summaryfile)
            law = run["mode"]
            from uuid import UUID
            if (run.get("visible_devices") != 1 or not UUID(run["gpu_uuid"]).int
                    or "H100" not in run["gpu_model"] or not run.get("job_id")):
                raise ValueError("The timing panel must identify its single allocated physical H100")
            if run.get("package_versions") != signature["runtime"]:
                raise ValueError("The timing panel must use the study's registered training runtime")
            if law not in LAWS or law in data or run["comparison"] != comparison or run.get("row_match") != row_match:
                raise ValueError("Provide one complete fixed-architecture panel for each decoding law")
            measured = {k:run[k] for k in ("selection_sha256","teacher_revision","seed","requested_turns","repetitions",
                         "warmup_turns_per_candidate_repeat","comparison","timing","torch","gpu_model","cuda_runtime",
                         "transformers","evaluation_source_sha256","candidate_order","checkpoint_sha256")}
            if shared is not None and measured != shared:
                raise ValueError("The two decoding panels use different data, weights or timing settings")
            shared = measured
            if (summary["run_sha256"] != sha_file(runfile) or summary["cycles_sha256"] != sha_file(rawfile)
                    or run["checkpoint_sha256"] != {k:v["sha256"] for k,v in candidates.items()}
                    or len(run["candidate_order"]) != len(candidates) or set(run["candidate_order"]) != set(candidates)
                    or run["selection_sha256"] != rows.sha256 or run["teacher_revision"] != signature["teacher_revision"]
                    or run["seed"] != signature["seed"] or run["repetitions"] < 1 or run["repetitions"] % len(candidates)
                    or run["requested_turns"] != min(signature["validation_prompts"] or len(rows),len(rows))):
                raise ValueError("The completed panel lacks the complete set of registered candidates or balanced rotations")
            protocol = summary["protocol"]
            fields = ("rows_sha256","temperature","max_new_tokens","decode","seed","accumulation",
                      "lr","clip","weight_decay","validation_prompts","source_sha256","runtime",
                      "screened_export","row_milestone")
            registered = curricula or {c:{k:signature[k] for k in ("warmup_input","refresh_anchors","warmup_steps","joint_steps")} for c in candidates}
            stored = dict(signature)
            if comparison == "duration":
                from .duration_compatibility import common_trainer_sources
                stored["source_sha256"] = common_trainer_sources(signature)
            if (any(protocol[k] != stored[k] for k in fields) or protocol["architecture"] != signature["config"]
                    or summary["curricula"] != registered):
                raise ValueError("Candidate architecture, corpus or training protocol differs from the study")
            n = run["requested_turns"]
            expected = {(id_,cut,seed): (group,source) for id_,group,source,cut,_,seed in selected_inputs(rows,run["seed"],n)}
            samples = {c:{} for c in candidates}
            with rawfile.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    label, repeat = row["candidate"],row["repeat"]
                    key = (row["id"],row["cut"],row["seed"])
                    if (label not in samples or row.get("gpu_uuid") != run["gpu_uuid"] or row["mode"] != law or row["step"] != candidates[label]["step"]
                            or not 0 <= repeat < run["repetitions"] or expected.get(key) != (row["group_id"],row["source"])
                            or (key,repeat) in samples[label]):
                        raise ValueError("Duplicate, foreign or unpaired validation cycle")
                    a,r,w = row["accepted"],row["reached"],row["widths"]
                    elapsed, tokens = row["cycle_seconds"],row["work"]["emitted_tokens"]
                    if (not 1 <= len(a) == len(r) == len(w) <= 4 or not math.isfinite(elapsed) or elapsed <= 0
                            or not 1 <= tokens <= signature["max_new_tokens"]
                            or any(not 0 <= x <= y <= z <= 7 or min(y,z)<1 for x,y,z in zip(a,r,w))):
                        raise ValueError("Invalid duration, token count or phase measurements")
                    samples[label][(key,repeat)] = (row["group_id"],row["source"],a,r,w,tokens,elapsed)
            expected_count = n * run["repetitions"]
            if len(expected) != n or any(len(v) != expected_count or summary["candidates"][k]["cycles"] != expected_count
                                          for k,v in samples.items()):
                raise ValueError("Incomplete fixed validation panel")
            data[law] = samples
            evidence[law] = {"summary_sha256":sha_file(summaryfile),"run_sha256":summary["run_sha256"],
                             "cycles_sha256":summary["cycles_sha256"],"job_id":run["job_id"],"gpu_uuid":run["gpu_uuid"]}
    finally:
        rows.close()
    if set(data) != set(required_laws):
        raise ValueError("Both greedy and stochastic panels are required")
    return data,evidence


def group_vectors(data,labels):
    vectors = defaultdict(lambda:defaultdict(dict))
    phase_report = {}
    sources = defaultdict(Counter)
    for law in LAWS:
        phase_report[law] = {}
        for label in labels:
            grouped = defaultdict(list)
            phases = {key:Counter() for key in PHASES}
            for group,source,a,r,w,tokens,elapsed in data[law][label].values():
                grouped[group].append((a[0],tokens,elapsed))
                if law == LAWS[0] and label == labels[0]:
                    sources[group][source] += 1
                for i,(accepted,reached,width) in enumerate(zip(a,r,w)):
                    phases[PHASES[i]].update(cycles=1,accepted=accepted,reached=reached,submitted=width)
            count = len(data[law][label])
            for group, values in grouped.items():
                vectors[group][law][label] = tuple(sum(col)/len(col) for col in zip(*values))
            phase_report[law][label] = {"phases":phases,"cycles":count,"recurrent_accepted_per_original_cycle":
                    sum(phases[k]["accepted"] for k in PHASES[1:])/count,
                    "committed_tokens_per_verification":sum(v[5] for v in data[law][label].values()) /
                        sum(v["cycles"] for v in phases.values())}
    strata = defaultdict(list)
    for group,counts in sorted(sources.items()):
        strata[min(counts,key=lambda s:(-counts[s],s))].append(group)
    return vectors,strata,phase_report


def contrast(vectors,group_ids,a,b,laws=LAWS):
    acceptance, relative_rate = 0.,0.
    for law in laws:
        totals = {}
        for label in (a,b):
            totals[label] = [sum(col) for col in zip(*(vectors[g][law][label] for g in group_ids))]
        va,vb = totals[a],totals[b]
        acceptance += (vb[0]-va[0])/len(group_ids)/len(laws)
        relative_rate += ((vb[1]/vb[2])/(va[1]/va[2])-1)/len(laws)
    return acceptance,relative_rate


def bounded_intervals(simulations):
    n=len(simulations)
    return [[ordered[int((n-1)*.025)],ordered[int((n-1)*.975)]] for ordered in map(sorted,zip(*simulations))]


def safeguards_required(signature):
    screened=signature.get("screened_export")
    return isinstance(screened,dict) and screened.get("rung")=="100k"


def decide(data,candidates,replicates=2000,seed=42, *, per_law_safeguard=False):
    labels = sorted(candidates,key=lambda label:candidates[label]["step"])
    vectors,strata,phases = group_vectors(data,labels)
    if len(vectors) < 2 or replicates < 2:
        raise ValueError("Paired bootstrap selection requires multiple groups and replicates")
    incumbent = labels[0]
    comparisons = []
    for challenger in labels[1:]:
        point = contrast(vectors,sorted(vectors),incumbent,challenger)
        rng = random.Random(seed)
        simulations = []
        law_draws={law:[] for law in LAWS} if per_law_safeguard else {}
        for _ in range(replicates):
            groups = [g for members in strata.values() for g in rng.choices(members,k=len(members))]
            simulations.append(contrast(vectors,groups,incumbent,challenger))
            for law,draws in law_draws.items():
                draws.append(contrast(vectors,groups,incumbent,challenger,(law,)))
        ci=bounded_intervals(simulations)
        law_intervals={law:bounded_intervals(draws) for law,draws in law_draws.items()}
        promote = ((ci[0][0] >= .10 and ci[1][0] >= -.05) or (ci[0][0] >= -.10 and ci[1][0] >= .05))
        promote = promote and all(bounds[0][0]>=-.10 and bounds[1][0]>=-.05 for bounds in law_intervals.values())
        comparisons.append({"incumbent":incumbent,"challenger":challenger,"promoted":promote,"per_law_intervals":law_intervals,
                            "first_accepted_difference":point[0],"first_accepted_ci95":ci[0],
                            "relative_cycle_throughput":point[1],"relative_cycle_throughput_ci95":ci[1]})
        if promote:
            incumbent = challenger
    return {"per_law_safeguard":per_law_safeguard,"selected":incumbent,"comparisons":comparisons,"phase_measurements":phases,
            "replicates":replicates,"bootstrap_seed":seed,"source_stratum_groups":{s:len(g) for s,g in strata.items()},
            "scope":"Exploratory checkpoint selection on paired validation turns. Final evaluation uses unseen inputs."}


def selection_plan(run,sig,eligible,selection,teacher_snapshot,evaluation_python=None):
    from .regenerated_rows import RegeneratedRows
    from .measure_reserve_candidates import evaluation_sources
    rows = RegeneratedRows(selection,split="validation_selection",revision=sig["teacher_revision"])
    try:
        if rows.sha256 != sig["validation_sha256"]:
            raise ValueError("The selection export differs from the training signature")
        turns = min(sig["validation_prompts"] or len(rows),len(rows))
        warm = min(2,len(rows))
    finally:
        rows.close()
    count = len(eligible)
    repeats = max(2,count)
    plan = {"candidates":count,"turns_per_law":turns,"repetitions_per_law":repeats,
            "measured_cycles":2 * count * repeats * turns,"warmup_cycles":2 * count * repeats * warm,
            "eligible_checkpoint_bytes":sum((run/v["path"]).stat().st_size for v in eligible.values()),
            "laws":list(LAWS),"candidate_order":list(eligible),"comparison":"curriculum"}
    plan.update(registry_sha256=sha_file(run/"study-candidates.json"),
                evaluation_source_sha256=evaluation_sources(),
                signature_sha256=sha_file(run/"run-signature.json"),selection_sha256=sig["validation_sha256"],
                checkpoint_sha256={k:v["sha256"] for k,v in eligible.items()},teacher_revision=sig["teacher_revision"])
    if safeguards_required(sig):
        plan["promotion_rule"]="pooled improvement plus per-law noninferiority"
    if teacher_snapshot is not None:
        plan["teacher_snapshot_sha256"] = sha_file(teacher_snapshot)
        python = evaluation_python or teacher_snapshot.resolve().parent.parent/"envs/team-peagle-cu124-py310/bin/python"
        if not python.is_absolute():
            raise ValueError("Register an absolute path to the qualified Experiment 2 evaluation interpreter")
        plan["evaluation_python"] = str(python)
        plan["evaluation_runtime"] = sig["runtime"]
        teacher = read(teacher_snapshot)
        if teacher["model_id"] != "Qwen/Qwen3-8B" or teacher["revision"] != sig["teacher_revision"]:
            raise ValueError("The evaluation plan requires the training run's frozen teacher")
        common = ["-m","training.measure_reserve_candidates","--compare","curriculum","--prompts",str(turns),
                  "--warmup-turns","2","--repeats",str(repeats),"--seed",str(sig["seed"]),
                  "--selection",str(selection.resolve()),"--teacher-snapshot",str(teacher_snapshot.resolve())]
        for k,v in eligible.items():
            common.extend(["--candidate",f"{k}={run.resolve()/v['path']}"])
        dirs = [run.resolve()/("selection-"+law) for law in LAWS]
        plan["python_arguments"] = [common + ["--decode",law,"--out",str(path)] for law,path in zip(LAWS,dirs)]
        plan["select_python_arguments"] = ["-m","training.select_reserve_checkpoint","select","--run",
             str(run.resolve()),"--selection",str(selection.resolve()),
             "--measurement",str(dirs[0]),"--measurement",str(dirs[1])]
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("list","plan","select"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--measurement",type=Path,action="append",default=[])
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--teacher-snapshot",type=Path)
    parser.add_argument("--evaluation-python",type=Path,help="Qualified Experiment 2 interpreter for the frozen GPU plan")
    args = parser.parse_args()
    if args.action == "select":
        from .train_reserve import exclusive_run
        with exclusive_run(args.run):
            selected = args.run / "selected-checkpoint.json"
            if args.selection is None:
                parser.error("Selection requires the frozen validation-selection export")
            sig,eligible = registry(args.run)
            data,evidence = checked_panel(args.measurement,sig,eligible,args.selection)
            results = decide(data,eligible,per_law_safeguard=safeguards_required(sig))
            results.update(candidate=eligible[results["selected"]],measurement_evidence=evidence,
                           registry_sha256=sha_file(args.run/"study-candidates.json"),source_sha256=sha_file(Path(__file__)))
            write_json(selected,results)
        return
    sig,eligible = registry(args.run)
    if args.action == "plan":
        if args.selection is None:
            parser.error("Planning requires the frozen validation-selection export")
        plan = selection_plan(args.run,sig,eligible,args.selection,args.teacher_snapshot,args.evaluation_python)
        print(json.dumps(plan,indent=2))
        return
    print(json.dumps([item for k,v in eligible.items() for item in ("--candidate",f"{k}={args.run/v['path']}")]))


if __name__ == "__main__":
    main()
