"""Time the same development quartets in three runtimes on one physical device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, TARGET, digest, read
from .group_native import NATIVE, schedule, run as native
from .math_panel import grade, verified
from .native_panel import question_block, requests
from .packet_cost import contrasts, grouped, reference, summarize, validate_native
from .packet_system import COMPACT, DEEP, METHODS, SERIAL, TREE, register
from .packet_study import MAX_HITS, run as controlled, score as rescore
from .packet_records import verify
from .paired import export

METHODS_ALL = [*METHODS, *NATIVE]
ARM = "dspine/"+DEEP
LOCAL = COMPACT+"/"+TREE
PAIRS = [(reference(k, SERIAL), k) for k in METHODS_ALL if reference(k, SERIAL) != k] + [
    ("dspine/graph-31", ARM), ("xpress/graph-512", ARM),
    (COMPACT+"/graph-7", LOCAL), ("sglang/dspine", ARM), ("vllm/dspark", ARM),
    ("sglang/dspine", LOCAL), ("vllm/dspark", LOCAL)]


def sequence_file():
    return "".join(f"{m}\t{phase if phase is not None else '-'}\n" for m, phase in schedule())


def relocate(data, target):
    """Reconstruct a receipt with the recorded path after verifying the current snapshot."""
    if Path(target).name != TARGET or Path(data["paths"]["target"]).name != TARGET:
        raise ValueError("Changed Qwen revision")
    return dict(data, paths=dict(data["paths"], target=target))


def design(args, recorded_target=None):
    if args.count not in (4, 24) or args.profile != "joint" or not args.mirrored:
        raise ValueError("Expected a mirrored native development group study")
    plan = requests(args.root, args.study, args.count, "joint", mirrored=True)
    custom, _ = register(args)
    if any(plan[k] != custom[k] for k in ("labels", "inputs", "warm", "cap", "eos", "count", "overlap")):
        raise ValueError("Different questions, stopping rule or warmup")
    if any(plan["paths"][k] != path for k, path in custom["paths"].items()):
        raise ValueError("Inconsistent released Qwen or draft weights")
    if recorded_target is not None:
        plan = relocate(plan, recorded_target)
        custom = relocate(custom, recorded_target)
    plan.update(controlled=digest(custom), native=list(NATIVE), program="packet-joint-v1")
    return plan


def prepare(args):
    data = design(args)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    (args.out/"schedule.tsv").write_text(sequence_file())
    print("REGISTERED", digest(data), data["labels"], flush=True)


def check_owner(identities, expected):
    keys = ("gpu", "slurm", "uuid", "host", "driver", "release", "target")
    if len(identities) != len(schedule()):
        raise ValueError("Incomplete engine order")
    identity = {k: identities[0][k] for k in keys}
    if (identity["gpu"] != GPUS[expected] or not all(identity.values())
            or any(any(x[k] != identity[k] for k in keys) for x in identities)):
        raise ValueError("Changed device, release or allocation")
    end = 0
    for info, (name, phase) in zip(identities, schedule(), strict=True):
        label = "development-groups" if name == "controlled" else name
        if (info["method"] != label or info.get("phase") != phase
                or not end < info["begin_ns"] < info["end_ns"]):
            raise ValueError("Unexpected engine order or overlapping native processes")
        end = info["end_ns"]
    return identity


def unpack(folder, expected):
    done = read(folder/"complete.json")
    info = done["identity"]
    if (done["sha256"] != sha_file(folder/"timing.jsonl") or done["checks"] != sha_file(folder/"checks.json")
            or info["requests"] != expected):
        raise ValueError("Different prompt panel, timings or checks")
    rows = [json.loads(line) for line in (folder/"timing.jsonl").read_bytes().splitlines()]
    return info, rows, read(folder/"checks.json")


def collect(args, plan, current):
    records, clocks, receipts = [], [], []
    for method, phase in schedule():
        folder = args.out/method
        if method == "controlled":
            custom = read(folder/"requests.json")
            if digest(custom) != plan["controlled"]:
                raise ValueError("Changed controlled panel")
            info, rows, checks = unpack(folder, plan["controlled"])
            verify(custom, rows, SERIAL, MAX_HITS)
            replay = rescore(args, relocate(custom, current), folder)
            if any(digest(checks[k]) != digest(v) for k, v in replay.items()):
                raise ValueError("Grading or verification paths changed")
        else:
            folder = folder/f"phase-{phase}"
            info, rows, checks = unpack(folder, digest(plan))
            validate_native(plan, method, phase, rows, checks)
        records.extend(rows)
        clocks.append(info)
        receipts.append(sha_file(folder/"complete.json"))
    return records, check_owner(clocks, args.gpu), receipts


def tables(folder, results, meta, verify_only):
    dest = folder/"complete.json"
    files = {}
    if not verify_only and dest.exists():
        raise FileExistsError("Use verify for a finished timing run")
    for name, records in results.items():
        path = folder/(name+".csv")
        buf = export(records).encode()
        if verify_only:
            if path.read_bytes() != buf:
                raise ValueError(f"Reconstructed {name} differs from stored results")
        else:
            with path.open("xb") as stream:
                stream.write(buf)
        files[name] = sha_file(path)
    receipt = dict(meta, files=files)
    if verify_only:
        if read(dest) != receipt:
            raise ValueError("The experiment receipt differs from the replay")
    else:
        write_json(dest, receipt)


def score(args):
    from transformers import AutoTokenizer
    data = read(args.out/"requests.json")
    args.count = data["count"]
    args.profile, args.mirrored = "joint", True
    if (design(args, data["paths"]["target"]) != data or (args.out/"schedule.tsv").read_text() != sequence_file()):
        raise ValueError("Frozen group plan changed")
    current = read(args.root/"teacher-snapshot.json")["path"]
    records, identity, receipts = collect(args, data, current)
    if identity["target"] != TARGET or identity["release"] != args.out.parent.name:
        raise ValueError("Different Qwen revision or code release")
    tok = AutoTokenizer.from_pretrained(current, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])
    def grader(index, ids):
        return grade(tok, ids, data["eos"], items[index].gold, data["cap"])
    cells = grouped(data, records, METHODS_ALL, grader)
    stats = summarize(data, cells, METHODS_ALL, SERIAL)
    pairs = contrasts(cells, data["count"], SERIAL, PAIRS)
    tables(args.out, dict(totals=stats, comparisons=pairs),
           dict(identity=identity, plan=digest(data), children=receipts, development=True),
           args.action == "verify")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "controlled", "engine", "score", "verify"))
    for key in ("root", "study", "match", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--gpu", choices=GPUS, required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--profile")
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--method", choices=NATIVE)
    p.add_argument("--phase", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.action == "controlled":
        plan = read(args.out/"requests.json")
        controlled(SimpleNamespace(**(vars(args) | {"count": plan["count"], "out": args.out/"controlled"})))
    elif args.action == "engine":
        native(args)
    elif args.action in ("score", "verify"):
        score(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
