"""Render aggregate results for the five freshly trained local-round1 drafters."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from .candidate_retention import sha_file
from .cluster.run_native_responses import checked_measurement
from .native_export_contract import TARGET
from .released_development import PANEL_SHA
from .sync_wandb import METHODS, native_checkpoint, training_status


def read(path):
    return json.loads(path.read_bytes())


def check(actual, expected):
    if any(actual.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Comparison evidence differs for {', '.join(k for k,v in expected.items() if actual.get(k)!=v)}")


def aggregate(summary, method, law):
    reserve = method == "experiment2"
    pair = summary["totals"][law] if reserve else summary["totals"]
    draft, qwen = pair["reserve" if reserve else "draft"], pair["qwen"]
    if summary["greedy_mismatches"] or summary["greedy_pairs"] != (64 if law == "greedy" else 0):
        raise ValueError("Invalid greedy parity coverage")
    for arm in (draft, qwen):
        secs, tokens = arm["request_seconds"], arm["committed_tokens"]
        if (arm["requests"] != 64 or type(tokens) is not int or tokens < 1 or not math.isfinite(secs) or secs <= 0
                or not math.isclose(arm["tokens_per_request_second"], tokens/secs)
                or not math.isclose(arm["gpu_seconds_per_1000_tokens"], 1000*secs/tokens)):
            raise ValueError("Full-response totals have inconsistent coverage or units")
    if reserve:
        rounds = summary["round_totals_by_mode"][law].values()
        accepted = sum(r["accepted"] for r in rounds)
        calls = sum(r["verifications"] for r in rounds)
        reported = summary["request_throughput_ratio_reserve_over_qwen"][law]
    else:
        accepted, calls = draft["accepted_tokens"], draft["verification_rounds"]
        reported = summary["request_throughput_ratio_draft_over_qwen"]
    ratio = draft["tokens_per_request_second"]/qwen["tokens_per_request_second"]
    if (not math.isclose(ratio, reported) or type(accepted) is not int or type(calls) is not int
            or calls < 0 or not 0 <= accepted <= min(7*calls, draft["committed_tokens"])):
        raise ValueError("Speedup or accepted-draft counts disagree with response totals")
    return dict(prompts=32, repeats=2, draft_tokens_per_s=draft["tokens_per_request_second"],
                qwen_tokens_per_s=qwen["tokens_per_request_second"], speedup=ratio,
                draft_mean_request_s=draft["request_seconds"]/64, qwen_mean_request_s=qwen["request_seconds"]/64,
                draft_gpu_s_per_1000=draft["gpu_seconds_per_1000_tokens"],
                qwen_gpu_s_per_1000=qwen["gpu_seconds_per_1000_tokens"],
                accepted_draft_tokens_per_verification=accepted/calls if calls else None,
                greedy_parity="64/64" if law=="greedy" else "independent samples")


def measurement(run, method, law, done, snapshot_sha):
    folder = run/"responses"/law
    complete = read(folder/"complete.json")
    config = read(folder/"run.json")
    if config.get("gpu_count") != 1 or "H100" not in str(config.get("gpu_model", "")):
        raise ValueError("Comparison requires a single H100")
    training_sha = sha_file(run/"training-complete.json")
    identity = dict(target_revision=TARGET, panel_sha256=PANEL_SHA, producer_commit=done["source_commit"])
    if method == "experiment2":
        check(complete, {"status":"passed","checkpoint_sha256":done["checkpoint_sha256"]})
        check(complete["identity"],dict(identity, arm="b-a8",law=law,producer_receipt_sha256=training_sha,
                                         step=done["optimizer"]["checkpoint_step"],snapshot_sha256=snapshot_sha))
        for name in ("run.json","summary.json","conditional-drift.json","responses.jsonl"):
            if sha_file(folder/name) != complete["files"][name]:
                raise ValueError(f"Changed response artifact: {name}")
        check(config,dict(target_revision=TARGET, panel_sha256=PANEL_SHA, target_snapshot_sha256=snapshot_sha,
                          update=done["optimizer"]["checkpoint_step"], checkpoint_sha256=done["checkpoint_sha256"],
                          panel_size=32,repeats=2,max_new_tokens=2048,batch_size=1,gpu_count=1,
                          decode=[law],temperature=1.0,training_purpose="study"))
        backend, weight, source = "ReserveB eager SDPA", done["checkpoint_sha256"], complete["identity"]["source_commit"]
    else:
        publication = read(folder/"publication.json")
        exported = run/"export/hpml_export.json"
        ex = read(exported)
        check(ex, dict(status="passed",method=method,target_revision=TARGET,producer_commit=done["source_commit"],
                       candidate_sha256=done["sha256"],training_receipt_sha256=training_sha,snapshot_sha256=snapshot_sha))
        check(publication["identity"],dict(identity,method=method,law=law,candidate_sha256=done["sha256"],
                                           export_receipt_sha256=sha_file(exported)))
        check(publication,dict(status="passed",completion_sha256=checked_measurement(folder,publication["identity"])))
        check(config,dict(snapshot_sha256=snapshot_sha,batch_size=1))
        backend, weight, source = config["backend"], done["sha256"], publication["identity"]["source_commit"]
    return dict(**aggregate(read(folder/"summary.json"),method,law),backend=backend, checkpoint_sha256=weight,
                training_commit=done["source_commit"], measurement_commit=source, gpu=config["gpu_model"],
                panel_sha256=PANEL_SHA, completion_sha256=sha_file(folder/"complete.json"))


def queue_states(root):
    states = {}
    for path in (root/"queue").glob("*.json"):
        stem, sep, suffix = path.name[:-5].rpartition(".")
        if sep and suffix in ("ready","active","finished"):
            try:
                unit = read(path)
            except FileNotFoundError:
                continue
            for spec in unit.get("produces",[]):
                artifact = str(spec.get("path",""))
                if "/responses/" in artifact:
                    result = root/"queue"/(stem+".result.json")
                    if suffix == "active":
                        attempts = sorted((root/"queue"/(stem+".attempts")).glob("*.json"))
                        status = read(attempts[-1])["state"] if attempts else "claimed"
                    elif result.exists():
                        status = read(result)["state"]
                    elif suffix == "finished":
                        raise ValueError(f"Finished benchmark lacks a result receipt: {stem}")
                    else:
                        status = "pending"
                    key = Path(artifact)
                    states[str(key.relative_to(root) if key.is_absolute() else key)] = status
    return states


def rows(root):
    inputs = root/"data/local-round1-training-inputs.json"
    data = read(inputs)
    check(data,dict(status="passed",target_revision=TARGET,rung="local-round1"))
    input_sha = sha_file(inputs)
    snapshot_sha = sha_file(root/"teacher-snapshot.json")
    scheduled = 2 * (data["training_eligibility"]["eligible_turns"]//512)
    states = queue_states(root)
    for method in METHODS:
        run = root/"study-local-round1"/f"{method}-s42"
        producer = run/"training-complete.json"
        done = read(producer) if producer.exists() else {}
        planfile = run/"execution-plan.json"
        if planfile.exists():
            check(read(planfile),dict(inputs_sha256=input_sha,arm="b-a8" if method=="experiment2" else method))
        if done:
            check(done,dict(status="passed",arm="b-a8" if method=="experiment2" else method,
                            teacher_revision=TARGET,plan_sha256=sha_file(planfile),source_commit=read(planfile)["source_commit"]))
            step = done["optimizer"]["checkpoint_step"]
            if step != scheduled:
                raise ValueError("Training completed at a different exposure")
        elif method == "experiment2":
            registry = run/"study-candidates.json"
            step = read(registry)["completed_steps"] if registry.exists() else 0
        else:
            step = native_checkpoint(root,run/"latest.pt")
        for law in ("greedy","stochastic"):
            folder = run/"responses"/law
            primary = folder/("complete.json" if method=="experiment2" else "publication.json")
            status = states.get(str(primary.relative_to(root)),states.get(str((folder/"complete.json").relative_to(root)),"pending"))
            row = dict(method=method,law=law,training=training_status(root,method,done),
                       durable_updates=step,planned_updates=scheduled,measurement=status)
            if primary.exists():
                if not done:
                    raise ValueError("Published benchmark lacks its training completion receipt")
                row.update(measurement="passed", **measurement(run,method,law,done,snapshot_sha))
            elif status == "complete":
                raise ValueError("Queue records a complete benchmark with a missing publication")
            yield row


FIELDS = ("method law training durable_updates planned_updates measurement prompts repeats draft_tokens_per_s "
          "qwen_tokens_per_s speedup draft_mean_request_s qwen_mean_request_s draft_gpu_s_per_1000 qwen_gpu_s_per_1000 "
          "accepted_draft_tokens_per_verification greedy_parity backend checkpoint_sha256 training_commit "
          "measurement_commit gpu panel_sha256 completion_sha256").split()


def markdown(records):
    labels = {"experiment2":"Experiment 2", "eagle3":"EAGLE-3", "peagle":"P-EAGLE", "dspark":"D-Spark", "dflash":"DFlash"}
    print("### Performance\n")
    print("The planned panel contains 32 development prompts with two repetitions per decoding arm. "
          "Metric cells show observations from verified measurements. A dash means a measurement is unavailable.\n")
    print("| Method | Decoding | Training updates | Measurement status | Qwen tokens/s | Draft tokens/s | Speedup | Draft GPU-s/1k tokens |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    def display(value):
        return "—" if value is None else f"{value:.4g}" if isinstance(value,float) else str(value)
    for row in records:
        progress = f"{row['durable_updates']}/{row['planned_updates']} ({row['training']})"
        cells = [labels[row["method"]],row["law"],progress,row["measurement"]]
        cells.extend(display(row.get(k)) for k in ("qwen_tokens_per_s","draft_tokens_per_s","speedup","draft_gpu_s_per_1000"))
        print("| " + " | ".join(cells) + " |")
    print("\n### Diagnostics\n")
    print("| Method | Decoding | Mean Qwen response (s) | Mean draft response (s) | Accepted draft tokens per verification | Greedy agreement |")
    print("|---|---|---:|---:|---:|---|")
    for row in records:
        cells = [labels[row["method"]],row["law"]]
        cells.extend(display(row.get(k)) for k in ("qwen_mean_request_s","draft_mean_request_s",
                                                    "accepted_draft_tokens_per_verification","greedy_parity"))
        print("| " + " | ".join(cells) + " |")
    print("\nTokens/s divides total emitted tokens by total request time. Speedup divides draft tokens/s by the "
          "paired Qwen tokens/s. GPU-seconds per 1,000 tokens measures wall time on one allocated GPU, including "
          "prompt processing, decoding, and CPU coordination during each request. Measuring time spent executing "
          "GPU kernels requires separate profiling. Accepted draft tokens count emitted proposals that the verifier accepts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,type=Path)
    parser.add_argument("--format", choices=("csv","markdown"),default="csv")
    args=parser.parse_args()
    records=list(rows(args.root.resolve()))
    if args.format=="csv":
        writer=csv.DictWriter(sys.stdout,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    else:
        markdown(records)


if __name__=="__main__":
    main()
