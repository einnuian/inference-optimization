"""Measure matched B selection cycles on one H100 using the eager training implementation."""
import argparse
from collections import Counter
import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import random
import socket
import time

import torch
from .regenerated_rows import RegeneratedRows
from .reserve_b import ReserveB, ReserveConfig
from .reserve_rollout import train_cycle
from .reserve_teacher import QwenBranchTeacher
from .train_reserve import output_cap, exclusive_run
from .released_development import device_uuid


def selected_inputs(rows, seed, limit):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for index in order[:limit]:
        row = rows[index]
        digest = hashlib.sha256(f"{seed}/validation/{row['id']}".encode()).digest()
        rng_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
        cut = random.Random(rng_seed).randrange(len(row["completion_ids"]))
        yield row["id"], row["group_id"], row.get("source"), cut, row["prompt_ids"] + row["completion_ids"][:cut], rng_seed


def readout(records):
    counts = Counter()
    inclusive = decode = 0.
    accepted = Counter()
    reached = Counter()
    by_round = {}
    for record in records:
        counts.update(record["work"])
        inclusive += record["total_seconds"]
        decode += record["cycle_seconds"]
        for phase, (a, r, w) in enumerate(zip(record["accepted"], record["reached"], record["widths"])):
            by_round.setdefault(phase, Counter()).update(cycles_reaching_round=1, accepted=a, reached=r, proposed=w)
            accepted.update(range(1, a + 1))
            reached.update(range(1, r + 1))
    return {"rounds": by_round, "cycles": len(records), "counts": dict(counts), "total_cycle_seconds": decode,
            "mean_cycle_seconds": decode / len(records), "total_including_prefill_seconds": inclusive,
            "committed_tokens_per_cycle_second": counts["emitted_tokens"] / decode,
            "committed_tokens_per_second_including_prefill": counts["emitted_tokens"] / inclusive,
            "accepted_per_proposed": counts["accepted_proposals"] / counts["proposed_tokens"],
            "accepted_per_reached": counts["accepted_proposals"] / counts["reached_proposals"],
            "accepted_per_reached_by_position": {j: accepted[j] / r for j, r in sorted(reached.items())}}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_sources():
    names = ("measure_reserve_candidates.py", "reserve_b.py", "reserve_teacher.py", "reserve_rollout.py",
             "training_measurements.py", "train_reserve.py", "regenerated_rows.py", "refresh_warmup.py",
             "released_development.py","duration_compatibility.py")
    return {name:file_hash(Path(__file__).with_name(name)) for name in names}


def build_candidate(record, config, device):
    if record.get("kind") == "cpu_rng_initialization":
        sig = record["signature"]
        if str(torch.get_default_dtype()) != record["dtype"] or version("torch") != sig["runtime"]["torch"]:
            raise ValueError("Replaying initialization requires the training Torch runtime and dtype")
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(record["torch_rng_state"])
            return ReserveB(config).to(device).eval()
    model = ReserveB(config).to(device).eval()
    model.load_state_dict(record["model"])
    return model


def comparison_fields(signature, comparison):
    fields = ("rows_sha256","temperature","max_new_tokens","decode","seed","accumulation","lr","clip",
              "weight_decay","validation_prompts","source_sha256","runtime")
    fixed = {k:signature[k] for k in fields}
    if comparison == "duration":
        from .duration_compatibility import common_trainer_sources
        fixed["source_sha256"] = common_trainer_sources(signature)
    fixed["screened_export"] = signature.get("screened_export")
    fixed["row_milestone"] = signature.get("row_milestone",[])
    curriculum = {k:signature[k] for k in ("warmup_input","refresh_anchors","warmup_steps","joint_steps")}
    if comparison == "architecture":
        fixed["curriculum"] = curriculum
    else:
        fixed["architecture"] = signature["config"]
    return fixed,curriculum


def bracket_identity(weight_path, weight_sha, record, threshold, side):
    if threshold is None:
        return None
    weight_path = weight_path.resolve()
    run = weight_path.parent.parent
    path = run / "study-candidates.json"
    registry = json.loads(path.read_text())
    signature_sha = hashlib.sha256(json.dumps(record["signature"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if not registry["study_complete"] or registry["signature_sha256"] != signature_sha:
        raise ValueError("Row matching requires the completed candidate registry from the same training run")
    bracket = registry["brackets"].get(str(threshold))
    if not bracket or not bracket["before_rows"] < threshold <= bracket["after_rows"]:
        raise ValueError("The run did not bracket the requested supervised-row milestone")
    step, actual = bracket[side+"_step"],bracket[side+"_rows"]
    registered = registry["candidates"][str(step)]
    if (record["step"] != step or record["supervised_rows"] != actual or registered["supervised_rows"] != actual
            or registered["sha256"] != weight_sha or (run/registered["path"]).resolve() != weight_path):
        raise ValueError("This checkpoint does not match the registered side of the requested row milestone")
    return {"milestone":threshold,"side":side,"actual_rows":actual,"difference_from_milestone":actual-threshold,
            "before_step":bracket["before_step"],"after_step":bracket["after_step"],
            "before_rows":bracket["before_rows"],"after_rows":bracket["after_rows"],"registry_sha256":file_hash(path)}


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(device) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This measurement requires one H100 with BF16 support")
    snapshot = json.loads(args.teacher_snapshot.read_text())
    rev = snapshot["revision"]
    if snapshot["model_id"] != "Qwen/Qwen3-8B" or Path(snapshot["path"]).name != rev:
        raise ValueError("Unexpected teacher snapshot")
    rows = RegeneratedRows(args.selection, split="validation_selection", revision=rev)
    if args.prompts is not None and args.prompts > len(rows):
        raise ValueError("The selection turn count is smaller than requested")
    candidates = {}
    for spec in args.candidate:
        label, path = spec.split("=", 1)
        if not label or label in candidates:
            raise ValueError("Supply distinct nonempty candidate names")
        candidates[label] = Path(path)
    teacher = AutoModelForCausalLM.from_pretrained(
        snapshot["path"], torch_dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    eos = teacher.generation_config.eos_token_id
    if eos is None:
        eos = teacher.config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    labels = list(candidates)
    repeats = args.repeats or max(2, len(labels))
    identity = {"selection_sha256": rows.sha256, "teacher_revision": rev, "seed": args.seed,
                "row_match": {"milestone":args.row_milestone,"side":args.bracket_side} if args.row_milestone else None,
                "requested_turns": args.prompts or len(rows), "mode": args.decode, "repetitions": repeats,
                "warmup_turns_per_candidate_repeat": args.warmup_turns,
                "comparison": args.compare, "timing": "eager batch-one synchronized host wall including verification, correction and cleanup",
                "candidate_order": labels, "checkpoint_sha256": {k: file_hash(v) for k, v in candidates.items()},
                "job_id": os.environ.get("SLURM_JOB_ID"), "torch": str(torch.__version__),
                "gpu_model": torch.cuda.get_device_name(device), "cuda_runtime": torch.version.cuda,
                "gpu_uuid":device_uuid(),"visible_devices":torch.cuda.device_count(),
                "package_versions":{name:version(name) for name in ("torch","transformers")},
                "node": socket.gethostname(), "transformers": version("transformers"),
                "evaluation_source_sha256": evaluation_sources()}
    tag = args.out / "run.json"
    if tag.exists():
        raise FileExistsError("Choose an unused measurement directory to preserve existing records")
    tag.write_text(json.dumps(identity, indent=2) + "\n")
    raw = args.out / "cycles.jsonl"
    grouped = {}
    comparison = None
    curricula = {}
    exposure = {}
    with raw.open("x") as handle:
        for repeat in range(repeats):
            rotated = labels[repeat % len(labels):] + labels[:repeat % len(labels)]
            for label in rotated:
                c = torch.load(candidates[label], mmap=True, weights_only=True, map_location="cpu")
                sig = c["signature"]
                if sig["runtime"] != identity["package_versions"]:
                    raise ValueError("Evaluation requires the training run's Torch and Transformers versions")
                for name in ("reserve_b.py", "reserve_teacher.py", "reserve_rollout.py", "training_measurements.py"):
                    if sig["source_sha256"].get(name) != identity["evaluation_source_sha256"][name]:
                        raise ValueError(f"Candidate and deployed inference source differ for {name}")
                if c.get("config", sig["config"]) != sig["config"]:
                    raise ValueError(f"Candidate configuration differs from its signed training record for {label}")
                if sig["teacher_revision"] != rev or sig["validation_sha256"] != rows.sha256:
                    raise ValueError(f"Selection corpus or target mismatch for {label}")
                settings,curricula[label] = comparison_fields(sig,args.compare)
                if comparison is not None and settings != comparison:
                    raise ValueError("Candidates used different training data or protocol")
                comparison = settings
                cfg = ReserveConfig(**sig["config"])
                model = build_candidate(c, cfg, device)
                step = c["step"] if "step" in c else c["completed_steps"]
                if repeat == 0:
                    bracket = bracket_identity(candidates[label],identity["checkpoint_sha256"][label],c,
                                               args.row_milestone,args.bracket_side)
                    exposure[label] = {"step":step,"completed_warmup_updates":min(step,sig["warmup_steps"]),
                                       "completed_joint_updates":max(0,step-sig["warmup_steps"]),
                                       "supervised_rows":c.get("supervised_rows"),"bracket":bracket}
                del c
                adapter = QwenBranchTeacher(teacher, cfg)

                def cycle(item):
                    row_id, group_id, source, cut, prefix, seed = item
                    stamps = []
                    def stamp():
                        torch.cuda.synchronize(device)
                        stamps.append(time.perf_counter())
                    rng = torch.Generator(device=device).manual_seed(seed)
                    stamp()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        sample = train_cycle(model, adapter, prefix, generator=rng, eos=eos, mode=args.decode,
                                             temperature=settings["temperature"], phase="joint",
                                             max_new_tokens=output_cap(prefix, settings["max_new_tokens"]),
                                             score_loss=False, after_prefill=stamp)
                    stamp()
                    return {"candidate": label, "step": step, "mode": args.decode, "repeat": repeat,"gpu_uuid":identity["gpu_uuid"],
                            "id": row_id, "group_id": group_id, "source": source, "cut": cut, "seed": seed, "accepted": sample.accepted,
                            "reached": sample.reached, "widths": sample.widths, "work": sample.work,
                            "total_seconds": stamps[2] - stamps[0], "cycle_seconds": stamps[2] - stamps[1]}

                for item in selected_inputs(rows, args.seed, min(args.warmup_turns, len(rows))):
                    cycle(item)
                for item in selected_inputs(rows, args.seed, args.prompts):
                    result = cycle(item)
                    print(json.dumps(result), file=handle, flush=True)
                    grouped.setdefault(label, []).append(result)
                del model, adapter
    rows.close()
    output = {"run_sha256": file_hash(tag), "cycles_sha256": file_hash(raw),
              "protocol": comparison, "curricula": curricula, "exposure":exposure,
              "candidates": {k: readout(v) for k, v in grouped.items()}}
    temp = args.out / "summary.partial"
    temp.write_text(json.dumps(output, indent=2) + "\n")
    temp.replace(args.out / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", choices=["architecture", "curriculum", "duration"], default="architecture")
    p.add_argument("--candidate", action="append", required=True, metavar="NAME=CHECKPOINT")
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompts", type=int)
    p.add_argument("--decode", choices=["greedy", "stochastic"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--row-milestone",type=int)
    p.add_argument("--bracket-side",choices=("before","after"))
    p.add_argument("--repeats", type=int, help="Default rotates every candidate through every order position")
    p.add_argument("--warmup-turns", type=int, default=2)
    args = p.parse_args()
    if (args.row_milestone is None) != (args.bracket_side is None) or (args.row_milestone is not None and args.row_milestone < 1):
        p.error("Pass a positive --row-milestone together with its --bracket-side")
    if args.warmup_turns < 1 or (args.repeats is not None and args.repeats < 1) or (args.prompts is not None and args.prompts < 1):
        p.error("Repeat, warmup, and selection counts must be positive")
    with exclusive_run(args.out):
        run(args)


if __name__ == "__main__":
    main()
