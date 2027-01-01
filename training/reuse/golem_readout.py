"""Time a fixed training vocabulary in Golem with the full serial Qwen reference."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time

import torch

from ..candidate_retention import sha_file, write_json
from . import golem_records, golem_study, readout_checks, readout_replay
from .artifacts import GPUS, TARGET, device_info, digest, read, source
from .golem_joint import DEVICES, PROFILE
from .golem_study import BASE, SERIAL, read_rows
from .math_panel import CAP, grade, verified
from .native_panel import finish, question_block, requests
from .packet_cost import contrasts, grouped, summarize
from .packet_joint import relocate, unpack
from .packet_layout import CAPACITY
from .packet_records import duration
from .readout_graph import build_pack, make_drafts
from .readout_order import WIDTH, load_order, verify_order
from .rivals import load_rival

PROGRAM = "golem-readout-v1"
FIXED = "dspine/graph-tree-best31-d31-fixed32768-flex-shared"
METHODS = {SERIAL: (1, False), BASE: (32, True), FIXED: (32, True)}
PAIRS = [(SERIAL, BASE), (SERIAL, FIXED), (BASE, FIXED)]


def register(args, order, provenance):
    verify_order(provenance)
    data = requests(args.root, args.study, args.count, PROFILE, mirrored=True)
    indices = range(4) if args.count == 4 else range(8, 32)
    if (args.count not in (4, 24) or args.gpu not in DEVICES or data["cap"] != CAP
            or data["labels"] != list(map(str, indices)) or data["count"] != args.count
            or len({tuple(x) for x in data["inputs"]}) != args.count
            or max(map(len, data["inputs"] + data["warm"])) + CAP + 63 > CAPACITY
            or digest(order.tolist()) != provenance["order_sha256"]):
        raise ValueError("Changed training vocabulary, development panel or response limit")
    data.update(program=PROGRAM, methods=list(METHODS), layouts={k: list(v) for k, v in METHODS.items()},
                frequency=provenance, packed_ids=digest(order[:WIDTH].tolist()))
    return data


def validate_checks(checks):
    golem_study.validate_verifier(checks)
    readout_checks.validate(checks["draft"])
    readout_replay.validate(checks["replay"])
    warm = checks["warm"]
    setup = checks["setup"]
    if (set(warm) != set(METHODS) or len({w["ids"] for w in warm.values()}) != 1
            or any(w["single"] != w["batch"] for w in warm.values())
            or any(not re.fullmatch("[a-f0-9]{64}", w[k]) for w in warm.values() for k in ("ids", "single"))
            or not all(duration(setup[k]) for k in ("order_seconds", "pack_seconds"))
            or setup["packed_bytes"] != WIDTH*4096*2 or setup["id_bytes"] != WIDTH*8):
        raise ValueError("Changed warmup paths, setup timings or packed matrix dimensions")


def prepare(args, data, warm, order, order_seconds):
    engine, checks = golem_study.prepare_verifier(data, warm)
    net = engine.target
    parts, revision = load_rival(args.root, "dspine", net)
    if revision != Path(data["paths"]["dspine"]).name:
        raise ValueError("Changed DSpine revision")
    head = net.get_output_embeddings()
    if head.weight.shape != (151936, 4096) or head.weight.dtype != torch.bfloat16:
        raise ValueError("Use the full BF16 Qwen3-8B output head")
    torch.cuda.synchronize()
    start = time.perf_counter()
    pack = build_pack(head.weight, order)
    torch.cuda.synchronize()
    checks["setup"] = dict(order_seconds=order_seconds, pack_seconds=time.perf_counter()-start,
                           packed_bytes=pack.packed.nbytes, id_bytes=pack.ids.nbytes)
    full, reduced = make_drafts(parts, net, pack)
    for draft in full+reduced:
        draft.capture()
    checks["draft"] = readout_checks.qualify(engine, full, reduced, warm, order)
    checks["replay"] = readout_replay.probe(full, reduced)
    drafts = {SERIAL: [None]*4, BASE: full, FIXED: reduced}
    checks["warm"] = golem_study.warmup(engine, drafts, warm, set(data["eos"]), None, methods=METHODS)
    if (head is not net.get_output_embeddings() or head.weight is not pack.weight
            or digest(pack.ids.tolist()) != data["packed_ids"]):
        raise ArithmeticError("Changed Qwen head or training IDs")
    validate_checks(checks)
    print("QUALIFIED", digest(checks), checks["setup"], flush=True)
    return engine, drafts, checks


def reconcile(data, rows, audits, order, grader, pack_seconds):
    stats = golem_records.verify(data, rows, audits, SERIAL, BASE, FIXED, fixed_readout=True)
    allowed = set(order[:WIDTH].tolist())
    if any(token not in allowed for row in audits if row["method"] == FIXED
           for path in row["events"] for step in path for token in step[4]):
        raise ArithmeticError("A reduced draft proposed a token outside its training vocabulary")
    for r in stats["measured"]:
        width = {SERIAL: 0, BASE: 151936, FIXED: WIDTH}[r["method"]]
        r["draft_scores"] = r["request_steps"]*31*width
    cells = grouped(data, rows, data["methods"], grader)
    totals = summarize(data, cells, data["methods"], SERIAL)
    for t in totals:
        # Each load is a separate service scenario with one reusable projection.
        t["seconds_with_one_pack"] = t["seconds"]+(pack_seconds if t["method"] == FIXED else 0.)
    return dict(stats=stats, components=golem_study.components(audits), totals=totals,
                comparisons=contrasts(cells, data["count"], SERIAL, PAIRS))


def score(args, data, rows, order, checks):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])

    def grader(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold, data["cap"])

    path = args.out/"paths.jsonl"
    result = reconcile(data, rows, read_rows(path), order, grader, checks["setup"]["pack_seconds"])
    return dict(paths=sha_file(path), **result)


@torch.inference_mode()
def run(args, data, order, order_seconds):
    source(args.root)
    info = device_info(args.gpu)
    info.update(method=PROGRAM, requests=digest(data), begin_ns=time.monotonic_ns())
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    engine, drafts, checks = prepare(args, data, warm, order, order_seconds)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    golem_study.evaluate(args.out, engine, data, prompts, drafts, set(data["eos"]), None, methods=METHODS)
    info.update(evaluation_peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    checks["results"] = score(args, data, read_rows(args.out/"timing.jsonl"), order, checks)
    finish(args.out, info, checks)


def verify(args, data, order, *, pilot=False):
    original = read(args.out/"requests.json")
    info, rows, checks = unpack(args.out, digest(original))
    if (digest(relocate(data, original["paths"]["target"])) != digest(original)
            or info["release"] != args.out.parent.name or info["target"] != TARGET
            or info["gpu"] != GPUS[args.gpu] or info["method"] != PROGRAM
            or not all(info[k] for k in ("uuid", "slurm", "host", "driver"))
            or not 0 < info["begin_ns"] < info["end_ns"]):
        raise ValueError("Changed experiment, device, release or checkpoint")
    validate_checks(checks)
    result = score(args, data, rows, order, checks)
    if digest(result) != digest(checks["results"]):
        raise ArithmeticError("Reconstructed results differ from the measurement")
    print("PILOT_VERIFIED" if pilot else "VERIFIED", info["slurm"], args.count,
          result["comparisons"], flush=True)


def verify_pilot(args, order, provenance):
    receipt = args.pilot/"complete.json"
    checksum = sha_file(receipt)
    identity = read(receipt)["identity"]
    gpu = next((name for name in DEVICES if GPUS[name] == identity["gpu"]), None)
    if gpu is None or identity["release"] != args.out.parent.name:
        raise ValueError("Use an A6000, L40 or L40S pilot from the same release")
    pilot = argparse.Namespace(root=args.root, study=args.study, out=args.pilot, gpu=gpu, count=4)
    verify(pilot, register(pilot, order, provenance), order, pilot=True)
    if sha_file(receipt) != checksum:
        raise ValueError("Pilot changed during verification")
    return checksum


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("measure", "verify"))
    for name in ("root", "study", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu", choices=DEVICES, required=True)
    parser.add_argument("--count", type=int, choices=(4, 24), required=True)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args(argv)
    if (args.count == 24) != (args.pilot is not None):
        parser.error("Supply --pilot only for the 24-question run.")
    release = args.out.parent.name
    if (not re.fullmatch("[a-f0-9]{40}", release)
            or args.action == "measure" and os.environ.get("REUSE_COMMIT") != release):
        parser.error("Place each run under the active release commit.")
    start = time.perf_counter()
    order, provenance = load_order(args.root)
    order_seconds = time.perf_counter()-start
    data = register(args, order, provenance)
    if args.pilot is not None:
        data["pilot_sha256"] = verify_pilot(args, order, provenance)
    if args.action == "measure":
        run(args, data, order, order_seconds)
    verify(args, data, order)


if __name__ == "__main__":
    main()
