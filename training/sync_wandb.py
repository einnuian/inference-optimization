"""Publish scalar progress from local-round1 receipts in one CPU-only pass."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from baselines.trial_wandb import upload_settings

ENTITY = "ayoadetayo-columbia-university"
PROJECT = "hpml-pretrained-baselines"
METHODS = ("experiment2", "eagle3", "peagle", "dspark", "dflash")
EXP2_ID = "lr1exp2s42b936d5bfae"
WORK_FIELDS = ("assistant_input_tokens", "input_tokens", "turn_exposures", "supervised_prediction_rows",
               "teacher_backbone_calls", "teacher_token_rows", "teacher_logit_rows", "base_draft_logit_rows",
               "verification_rounds", "reached_proposals", "accepted_proposals", "proposed_tokens", "emitted_tokens")
RESPONSE_FIELDS = ("requests", "committed_tokens", "request_seconds", "gpu_seconds",
                   "tokens_per_request_second", "gpu_seconds_per_1000_tokens", "proposed_tokens",
                   "accepted_tokens", "verification_rounds")
VALIDATION_FIELDS = ("selection_native_loss", "prediction_weight", "joint_reached_kl", "loss_rows",
                     "committed_tokens_per_round", "rounds", "turns", "epoch")


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return
    with stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def numerical(record, fields, prefix=""):
    return {prefix + dest: record[key] for key, dest in fields if
            type(record.get(key)) in (int, float) and math.isfinite(record[key])}


def metrics(row):
    out = numerical(row, (("kl","train/kl"), ("native_loss","train/native_loss"), ("grad_norm","train/gradient_norm"),
                          ("lr","train/learning_rate"), ("supervised_rows","train/supervised_rows_total"),
                          ("loss_rows","train/supervised_rows_this_update"), ("peak_bytes","compute/peak_allocated_gpu_bytes"),
                          ("peak_device_bytes","compute/peak_allocated_gpu_bytes"),
                          ("pre_update_candidate_io_seconds","compute/candidate_save_seconds")))
    out["train/update"] = row["step"]
    if row.get("phase") in ("warmup","joint"):
        out["train/phase"] = row["phase"]
    # ReserveB writes per-update elapsed_seconds. Native training uses that
    # field for cumulative launch duration and records per-update time below.
    if row.get("phase") in ("warmup", "joint"):
        out.update(numerical(row, [("elapsed_seconds", "compute/update_seconds")]))
    work = row.get("training_work", {})
    out.update(numerical(work, ((key,key) for key in WORK_FIELDS), "work/"))
    if "supervised_prediction_rows" in work:
        out.update(numerical(work, [("supervised_prediction_rows","train/supervised_rows_this_update")]))
    timings = row.get("gpu_training_timing", [])
    seconds = [r["training_step_wall_seconds"] for r in timings if
               type(r.get("training_step_wall_seconds")) in (int,float) and math.isfinite(r["training_step_wall_seconds"])]
    if seconds:
        out["compute/update_seconds"] = max(seconds)
    return out


def native_checkpoint(root, checkpoint):
    if not checkpoint.is_file():
        return 0
    python = root / "envs/baselines-torch291-cu126/bin/python"
    code = ("import sys,torch; d=torch.load(sys.argv[1], map_location='meta', mmap=True, weights_only=True); "
            "print(int(d['steps']))")
    value = subprocess.check_output([str(python), "-c", code, str(checkpoint)], text=True, timeout=90,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return int(value.strip())


def optimizer_rows(run, reserve):
    # The native audit persists replay attempts. A newer launch supersedes unfinished higher steps.
    rows = {}
    latest = {}
    validations = {}
    for row in records(run / "optimizer-work.jsonl"):
        step = row["step"]
        if type(step) != int or step < 1:
            raise ValueError("Invalid optimizer update")
        if step <= latest.get("train/update", 0):
            rows = {s:v for s,v in rows.items() if s < step}
        latest = metrics(row)
        rows[step] = latest
    if reserve:
        latest = {}
        for row in records(run / "metrics.jsonl"):
            step = row["step"]
            # After requeue, metrics.jsonl is truncated to the durable checkpoint;
            # match the observed execution timing to avoid mixing two attempts.
            item = metrics(row)
            if step in rows and rows[step].get("compute/update_seconds") == item.get("compute/update_seconds"):
                rows[step] = {**rows[step], **item}
                if "train/kl" in item and step > latest.get("train/update", 0):
                    latest = rows[step]
                if "selection" in row:
                    validations[step] = numerical(row["selection"], ((k,k) for k in VALIDATION_FIELDS))
    return rows, latest, validations


def training_status(root, method, done):
    if done.get("status") == "passed":
        return "complete"
    queue = root / "queue"
    matches = sorted(queue.glob(f"local-round1-train-{method}-*.attempts/*.json"))
    if matches:
        state = read(matches[-1]).get("state")
        if state in ("running","claimed","interrupted","failed","blocked"):
            return state
    return "queued" if any(queue.glob(f"local-round1-train-{method}-*.ready.json")) else "awaiting_training_receipt"


def benchmarks(run, method):
    out = {}
    for law in ("greedy","stochastic"):
        folder = run / "responses" / law
        done = read(folder / "complete.json")
        if not done:
            continue
        if done.get("status") != "passed" or done["files"]["summary.json"] != digest(folder / "summary.json"):
            raise ValueError("Response summary failed its publication digest check")
        raw = read(folder / "summary.json")
        if method == "experiment2":
            if done["identity"]["law"] != law or done["identity"]["arm"] != "b-a8":
                raise ValueError("Experiment 2 benchmark identity differs")
            pair = raw["totals"][law]
            speedup = raw["request_throughput_ratio_reserve_over_qwen"]
            draft = "reserve"
        else:
            if done["law"] != law or done["method"] != method:
                raise ValueError("Native response identity differs")
            pair = raw["totals"]
            speedup = {law: raw["request_throughput_ratio_draft_over_qwen"]}
            draft = "draft"
        prefix = "inference/" + law + "/"
        out[prefix+"status"] = "passed"
        out.update(numerical(speedup, [(law,"speedup_vs_qwen")], prefix))
        for arm in ("qwen",draft):
            out.update(numerical(pair[arm], ((k,k) for k in RESPONSE_FIELDS), prefix+arm+"/"))
    return out


def snapshot(root, method):
    run = root / "study-local-round1" / f"{method}-s42"
    input_path = root / "data/local-round1-training-inputs.json"
    inputs = read(input_path)
    if inputs.get("status") != "passed" or inputs.get("rung") != "local-round1":
        raise ValueError("A passing local-round1 input receipt is required")
    data_sha = digest(input_path)
    plan = read(run / "execution-plan.json")
    if plan and (plan["inputs_sha256"] != data_sha or plan["arm"] != ("b-a8" if method=="experiment2" else method)):
        raise ValueError("Training plan has a different method or corpus")
    exp = method == "experiment2"
    run_id = EXP2_ID if exp else f"lr1{method}s42{data_sha[:12]}"
    config = {"sync_study":"local-round1", "sync_seed":42, "sync_method":method, "sync_inputs_sha256":data_sha,
              "sync_target_revision":inputs["target_revision"]}
    eligibility = inputs["training_eligibility"]
    config.update(sync_eligible_training_turns=eligibility["eligible_turns"],
                  sync_validation_turns=inputs["selection_turns"])
    if plan:
        config.update(sync_effective_batch_turns=plan["exposure"]["global_batch_turns"],
                      sync_scheduled_updates=plan["exposure"]["optimizer_steps_each_method"])
        config["sync_training_commit"] = plan["source_commit"]
    done = read(run / "training-complete.json")
    # Read checkpoint before the journals. Concurrent appends can add observations but
    # cannot promote a later step into the confirmed checkpoint history.
    if done.get("status") == "passed":
        if done["plan_sha256"] != digest(run / "execution-plan.json"):
            raise ValueError("The training receipt refers to a different optimizer plan")
        durable = done["optimizer"]["checkpoint_step"]
    elif exp:
        durable = read(run / "study-candidates.json").get("completed_steps",0)
    else:
        durable = native_checkpoint(root, run / "latest.pt")
    rows, observed, validations = optimizer_rows(run, exp)
    if exp:
        # metrics.jsonl is the post-validation record. The append-only work audit
        # alone can precede completion of validation and lacks the KL.
        history = {s:r for s,r in rows.items() if s <= durable and "train/kl" in r}
    else:
        history = {s:r for s,r in rows.items() if s <= durable}
    for s, v in validations.items():
        if s in history:
            history[s] = {**history[s], **{"validation/"+k:n for k,n in v.items()}}
    summary = {"progress/durable_updates":durable, "progress/observed_updates":observed.get("train/update",0),
               "progress/training_status":training_status(root, method, done),
               "sync/mode":"automatic scalar receipt sync", "progress/phase":observed.get("train/phase","native" if not exp and observed else "pending"),
               **{"observed/"+k:v for k,v in observed.items()}}
    if plan:
        summary["progress/scheduled_updates"] = plan["exposure"]["optimizer_steps_each_method"]
    val = validations[max(validations)] if validations else {}
    if not exp:
        epochs = sorted(run.glob("epoch-*.json"))
        for path in epochs:
            row = read(path)
            if "selection_native_loss" in row:
                val = numerical(row, ((k,k) for k in VALIDATION_FIELDS))
                epoch_step = (plan["exposure"]["native_steps_per_epoch"]*row["epoch"]) if plan else None
                if epoch_step in history:
                    history[epoch_step] = {**history[epoch_step], **{"validation/"+k:v for k,v in val.items()}}
    summary.update({"validation/"+k:v for k,v in val.items()})
    summary["validation/status"] = "available" if val else "pending"
    results = benchmarks(run, method)
    summary.update(results)
    count = sum(results.get("inference/"+law+"/status")=="passed" for law in ("greedy","stochastic"))
    summary["inference/status"] = ("complete" if count==2 else "partial" if count else
                                   "pending benchmark" if done else "pending trained checkpoint")
    return run_id, config, history, summary


def remote_state(wandb, run_id):
    api = wandb.Api(timeout=60)
    found = list(api.runs(f"{ENTITY}/{PROJECT}", filters={"name": run_id}, per_page=1))
    if not found:
        return None, {}
    remote = found[0]
    if remote.id != run_id:
        raise ValueError("W&B returned a different run")
    steps = {}
    for row in remote.scan_history(use_cache=False):
        if "train/update" not in row:
            continue
        step = row["train/update"]
        if type(step) not in (int,float) or step < 1 or int(step) != step or int(step) in steps:
            raise ValueError("Remote history contains an ambiguous optimizer update")
        steps[int(step)] = row
    return remote, steps


def server_summary(remote):
    raw = getattr(remote, "_attrs", {}).get("summaryMetrics")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        return raw
    return dict(remote.summary)


def changes(current, expected):
    different = {}
    for key, value in expected.items():
        old = current.get(key)
        if old == value:
            continue
        if type(value) is float and type(old) in (float, int) and math.isclose(old, value, rel_tol=1e-8, abs_tol=1e-14):
            continue
        different[key] = value
    return different


def sync_run(wandb, root, method, timestamp):
    run_id, config, history, summary = snapshot(root, method)
    remote, logged = remote_state(wandb, run_id)
    existing_config = dict(remote.config) if remote is not None else {}
    if existing_config.get("inputs_sha256", config["sync_inputs_sha256"]) != config["sync_inputs_sha256"]:
        raise ValueError("Existing run tracks another input receipt")
    if any(key in existing_config and existing_config[key] != value for key,value in config.items()):
        raise ValueError("Existing run and current input identities differ")
    local_end, remote_end = max(history, default=0), max(logged, default=0)
    if sorted(history) != list(range(1, local_end+1)) or sorted(logged) != list(range(1, remote_end+1)):
        raise ValueError("Optimizer history is missing an earlier durable update; retry the source and server reads")
    if remote_end > local_end:
        raise ValueError("The current scalar journal does not cover the confirmed W&B history; retry this pass")
    for step, previous_row in logged.items():
        shared = {key:value for key,value in history[step].items() if key in previous_row}
        if changes(previous_row, shared):
            raise ValueError(f"Recorded optimizer scalars differ at an already published update {step}")
    if max(logged,default=0) > summary["progress/durable_updates"]:
        raise ValueError("Remote history is ahead of the local durable checkpoint")
    if summary["progress/training_status"] == "complete":
        expected_steps = list(range(1,summary["progress/scheduled_updates"]+1))
        if sorted(history) != expected_steps:
            raise ValueError("Completed training does not have a complete scalar history")
    new_steps = sorted(history.keys() - logged.keys())
    summary["progress/history_points"] = len(set(logged) | set(history))
    current = server_summary(remote) if remote is not None else {}
    if new_steps or remote is None or changes(current, summary) or changes(existing_config, config):
        settings = upload_settings(wandb)
        init = dict(entity=ENTITY, project=PROJECT, id=run_id, resume="must" if remote is not None else "allow",
                    mode="online", settings=settings)
        if remote is None:
            init.update(name=f"local-round1 {method} s42", group="local-round1", job_type="training-progress")
        with tempfile.TemporaryDirectory(prefix="wandb-local-round1-") as tmp:
            with wandb.init(dir=tmp, **init) as active:
                active.config.update(config, allow_val_change=False)
                if remote is None or new_steps:
                    active.define_metric("train/update")
                    for namespace in ("train","compute","work","validation"):
                        active.define_metric(namespace+"/*", step_metric="train/update")
                for step in new_steps:
                    active.log(history[step])
                active.summary.update({**summary,"progress/as_of_utc":timestamp})
        for delay in (0, 2, 5, 10):
            if delay:
                time.sleep(delay)
            try:
                remote, confirmed = remote_state(wandb, run_id)
            except Exception as exc:
                issue = f"read API ({type(exc).__name__})"
                continue
            if remote is None:
                issue = "run visibility"
            elif changes(dict(remote.config), config):
                issue = "configuration"
            elif changes(server_summary(remote), summary):
                issue = "summary"
            elif not (logged.keys() | history.keys()) <= confirmed.keys():
                issue = "history coverage"
            elif any(changes(confirmed[s], history[s]) for s in new_steps):
                issue = "history scalars"
            else:
                break
        else:
            raise RuntimeError(f"W&B readback for {method} remains unconfirmed after four reads ({issue})")
    return {"run_id":run_id, "url":f"https://wandb.ai/{ENTITY}/{PROJECT}/runs/{run_id}",
            "durable_updates":summary["progress/durable_updates"], "training_status":summary["progress/training_status"],
            "inference_status":summary["inference/status"], "history_points":summary["progress/history_points"]}


def once(wandb, root):
    from .candidate_retention import write_json

    folder = root / "tracking/wandb-auto-sync"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"upload.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        timestamp = datetime.now(timezone.utc).isoformat()
        verified = {}
        errors = {}
        for method in METHODS:
            try:
                verified[method] = sync_run(wandb,root,method,timestamp)
            except Exception as exc:
                errors[method] = type(exc).__name__
                print(f"{method} sync error: {type(exc).__name__}: {exc}",file=sys.stderr)
        finished = not errors and all(r["training_status"]=="complete" and r["inference_status"]=="complete"
                                      for r in verified.values())
        write_json(folder/"sync-status.json", {"as_of_utc":timestamp,"all_complete":finished,"runs":verified,"errors":errors})
        if errors:
            raise RuntimeError("W&B sync incomplete for: "+", ".join(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--once",action="store_true",required=True)
    args = p.parse_args()
    os.environ.update(WANDB_DISABLE_CODE="true", WANDB_DISABLE_GIT="true", WANDB_CONSOLE="off",
                      WANDB_ERROR_REPORTING="false")
    import wandb

    once(wandb,args.root.resolve())


if __name__=="__main__":
    main()
