"""Compare ordinary Qwen, native Compact and registered score reuse implementations."""
from __future__ import annotations

from copy import copy
import math
import re
import time

import torch

from ..candidate_retention import sha_file
from .artifacts import read
from .compact import Config
from .fold_benchmark import CHAIN, ORIGINAL, TREE
from .folded import Folded
from .history_benchmark import explicit, methods_for
from .retrieval_benchmark import EARLY
from .score_graph import EagerScores, GraphScores, TreeScores
from .score_probe import METHODS as PROBES
from .score_readout import CachedScores
from .score_replay import BASES, MODELS, TRAIN_RELEASE, load, verify

CONTEXT = "offline/c9e911be44717fe6f7951513f81d5091f87aa098/14393909-0"
REPLAY = "offline/402bfe83c05747f5ae9084361a50b93da630424b/14393959-0"
STUDENTS = "pilot/"+TRAIN_RELEASE+"/score"
NAMES = {**{k: k for k in BASES}, "original": "compact-read-repeat",
         "separate": "compact-separate", "scores": "compact-scores"}
FOLDED, REUSE = "compact-folded", "compact-cached"
GRAPH = (CHAIN, TREE)


def methods():
    return ([(k, p) for k in NAMES.values() for p in ORIGINAL] +
            [(k, p) for k in (FOLDED, REUSE) for p in GRAPH])


def hashes(data):
    models = data["students"]
    if (set(models) != set(NAMES.values()) or len(set(models.values())) != len(models)
            or any(models[k] != EARLY[k][-1] for k in BASES)
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in
                   (*models.values(), data["paired"], data["training"]))):
        raise ValueError("Changed Compact checkpoints or CPU run")


def registered(root):
    """Require a successful, matching replay before measuring complete responses."""
    study = root/"research-reuse-dec12"
    training = study/STUDENTS/"trained.json"
    paired = study/REPLAY/"study.json"
    manifest, prior = read(training), read(paired)
    verify(manifest, study/CONTEXT)
    if (prior["release"] != REPLAY.split("/")[1] or prior["sha256"] != sha_file(study/REPLAY/"paired.csv")
            or prior["training"] != sha_file(training)
            or prior["verified"] != sha_file(study/CONTEXT/"contexts.json")
            or set(prior["models"]) != set(MODELS)
            or any(prior["models"][name[:-3]] != h
                   for name, h in manifest["checkpoints"].items())
            or any(set(prior["totals"][group]) !=
                   {k+"_"+metric for k in PROBES for metric in ("chain", "tree15", "tree31")}
                   for group in ("selection", "additional"))):
        raise ValueError("Completion study differs from the CPU comparison")
    data = dict(students={NAMES[k]: v for k, v in prior["models"].items()},
                paired=sha_file(paired), training=sha_file(training))
    hashes(data)
    return data


SOURCES = {**{v: k for k, v in NAMES.items()}, FOLDED: "compact", REUSE: "scores"}


def policy(name, p, model, decoder, net, *, projection=None):
    """Build the same policy for interleaved and single-policy comparisons.

    A shared readout provides immutable weights. Each accelerated score
    runner owns its own circular history, including during graph capture.
    """
    if (name, p) not in methods() or (projection is not None and name not in (FOLDED, REUSE)):
        raise ValueError("Unknown score policy or extra projection")
    key = SOURCES[name]
    if key in BASES:
        pair, = methods_for(model, decoder, net, capture=False, policies=(p,)).values()
        if name == FOLDED:
            if projection is not None and (type(projection) is not Folded or projection.model is not model):
                raise ValueError("Different folded model")
            pair[1].readout = (projection if projection is not None
                               else Folded(model, decoder.get_output_embeddings()))
        return pair
    if model.arm != key:
        raise ValueError("Different history model")
    if p in ("fresh", "native"):
        engine = net if p == "native" else decoder
        return engine, EagerScores(model, engine)
    options = dict(cached=name == REUSE, projection=projection)
    if p == CHAIN:
        return decoder, GraphScores(model, decoder, **options)
    return decoder, TreeScores(model, decoder, 31, **options)


def prepare(models, decoder, net, *, capture):
    """Expose all direct controls and two faster implementations of fixed weights."""
    if set(models) != set(MODELS):
        raise ValueError("Missing Compact controls")
    if capture:
        torch.cuda.synchronize()
    start = time.perf_counter()
    head = decoder.get_output_embeddings()
    base = Folded(models["compact"], head)
    if capture:
        torch.cuda.synchronize()
    middle = time.perf_counter()
    cached = CachedScores(models["scores"], head)
    if capture:
        torch.cuda.synchronize()
    stop = time.perf_counter()
    info = dict(base_seconds=middle-start, score_seconds=stop-middle,
                projection_bytes=cached.nbytes, history_bytes=cached.cache_bytes)
    shared = {FOLDED: base, REUSE: cached}
    runners = {(name, p): policy(name, p, models[SOURCES[name]], decoder, net, projection=shared.get(name))
               for name, p in methods()}
    if list(runners) != methods():
        raise ValueError("Unexpected Compact comparison")
    if capture:
        for (_, p), (_, draft) in runners.items():
            if p in GRAPH:
                draft.capture()
    return runners, info


def check(runners, warm):
    """Record proposal drift and check that every captured graph replays its own policy."""
    output = []
    for _, x in warm:
        decoder = runners[REUSE, CHAIN][0]
        n = x.size(1)
        out = decoder(x, decoder.all_pos[None, :n], decoder.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([x, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
        result = {}
        for k in ("compact", FOLDED, NAMES["scores"], REUSE):
            for p in GRAPH:
                engine, d = runners[k, p]
                if engine is not decoder:
                    raise ValueError("Verifier changed")
                d.begin(tokens, out, None, n)
                block, _ = d.propose(tokens, n)
                def record(runner, ids):
                    return ids[0].tolist() if p == CHAIN else explicit(ids, runner.refiner.tree)
                result[k, p] = record(d, block.ids)
                # The eager search assigns new grid and tree objects. Leave the
                # live runner bound to the graph's fixed output addresses.
                eager = copy(d)
                eager.refiner = copy(d.refiner)
                if result[k, p] != record(eager, eager.forward()):
                    raise ValueError("Graph differs from direct policy evaluation")
        for a, b in (("compact", FOLDED), (NAMES["scores"], REUSE)):
            if any(runners[a, p][1].model is not runners[b, p][1].model for p in GRAPH):
                raise ValueError("Readout changed model weights")
            output.append(dict(method=b, same=sum(i == j for i, j in
                               zip(result[a, CHAIN], result[b, CHAIN], strict=True)),
                               common=len(set(result[a, TREE]) & set(result[b, TREE]))))
    return output


def bind(root, data, decoder, net, warm):
    study = root/"research-reuse-dec12"
    models, sha, _ = load(study, study/STUDENTS, study/CONTEXT)
    if ({NAMES[k]: h for k, h in sha.items()} != data["students"]
            or {k: data[k] for k in ("students", "paired", "training")} != registered(root)):
        raise ValueError("Changed checkpoint or release")
    runners, info = prepare({k: m.cuda() for k, m in models.items()}, decoder, net, capture=True)
    info["paired"] = check(runners, warm)
    validate(info)
    return runners, info


def validate(info, c=Config()):
    if (info["projection_bytes"] != 2*c.vocab*c.width
            or info["history_bytes"] != (2*c.vocab+20)*c.window
            or any(not math.isfinite(info[k]) or info[k] <= 0
                   for k in ("base_seconds", "score_seconds"))
            or [x["method"] for x in info["paired"]] != [FOLDED, REUSE]*2
            or any(not 0 <= x["same"] <= 7 or not 0 <= x["common"] <= 31 for x in info["paired"])):
        raise ValueError("Incomplete projection checks")


def validate_records(records, count):
    for i in range(count):
        ref = records["target/serial"][0, i]["ids"]
        if records["target/serial"][1, i]["ids"] != ref:
            raise ValueError("Serial output changed")
        for key, policy in methods():
            if policy == "native":
                continue
            samples = records[key+"/"+policy]
            for rep in (0, 1):
                row = samples[rep, i]
                if row["ids"] != ref or not re.fullmatch("[0-9a-f]{64}", row.get("trace", "")):
                    raise ValueError("Controlled tokens differ or proposal trace missing")
                for field in ("trace", "rounds", "accepted"):
                    if row[field] != samples[0, i][field]:
                        raise ValueError("Proposal path changed across repeats")
                    if policy == "fresh" and row[field] != records[key+"/"+CHAIN][rep, i][field]:
                        raise ValueError("Direct and captured chains diverged")
