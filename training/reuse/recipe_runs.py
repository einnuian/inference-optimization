"""Bind each training comparison to its registered data, step and greedy replay."""
from __future__ import annotations

from dataclasses import asdict

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .compact import Config
from .diagnostic import read_compact
from .extra import PARENT
from .paired import load
from .revisit import ORIGINAL, RULES, check_pass, schedule
from .selection import FEATURES
from .supervision import selection
from .train import BATCH, DATA_SHA, SEED, STEPS

ORDER = ORIGINAL
TRANSFER = "83ca3846848d0933598eb38fb2ca81d6d24acc0c"
ACCUMULATION = "711f5f847f719dd994b5150bfc7f40fccaa9ef6c"
DEPTH = "450fa670914661481cd4e89725cf19d370439cc5"
REVISIT = "44843100399887226bbdbc1c767225042540bcf4"
PILOT = "fe87a3d5e11bd112d54303201dcc4ac45e433f57"
FULL = "369152f4cc06bcf50f180e8a278440eb92fe1a9a"
POLICIES = ("graph-7", "graph-tree-recursive-15-segments")


def signatures(step, *, wide_control=False, detached=False, repeated=False):
    """The early screen includes the authors' anchor rule. All final fits use matched starts."""
    if step not in (256, STEPS) or (wide_control and step != 256) or (detached and not wide_control):
        raise ValueError("Unregistered update")
    if repeated and step != STEPS:
        raise ValueError("Require all nine passes before comparing resampled models")
    pilot = step == 256
    shared = dict(model=asdict(Config()), teacher=TARGET, data=DATA_SHA, seed=SEED, order=ORDER,
                  steps=STEPS, limit=step, batch=BATCH, torch="2.9.1+cu126")
    common = dict(shared, sampler="matched", selection=FEATURES, chunk=64,
                  release=PILOT if pilot else FULL, gpu="cpu" if pilot else "A6000|l40|l40s")
    control = common if pilot else dict(shared, release=PARENT, gpu="A6000")
    specs = {f"prefix-{step}": dict(control, mode="prefix", anchors=64)}
    for cap in (64, 512):
        specs[f"overlap-matched-{cap}-{step}"] = dict(common, mode="overlap", anchors=cap)
    if repeated:
        base = f"overlap-matched-64-{step}"
        comparison = {base: specs[base]}
        for rule in RULES:
            plan = schedule(selection(range(18618), BATCH*STEPS), rule, SEED)
            comparison[f"overlap-matched-64-{rule}-{step}"] = dict(
                specs[base], release=REVISIT, order=digest(plan.order), revisit=plan.signature())
        return comparison
    if wide_control:
        specs["prefix-matched-512-256"] = dict(control, mode="prefix", anchors=512,
                                               release="d259a58dcc671131beb2ff7dba35a1c60bd4a1b3")
    if pilot:
        specs["overlap-assistant-512-256"] = dict(common, mode="overlap", anchors=512, sampler="assistant")
    if detached:
        specs["detached-matched-64-256"] = dict(common, mode="detached", anchors=64,
                                                release="80bf56b7466db374a808ba9164c7930b7f07c8cb")
    return specs


def transfer_signatures():
    """Time the complete transfer beside the three final one-pass controls."""
    from .dspark_updates import signature
    specs = signatures(STEPS)
    fields = signature()
    specs["overlap-assistant-512-deepspec-360"] = dict(
        specs["overlap-matched-512-2304"], release=TRANSFER, **fields)
    return specs


def exposure(runs):
    updates = {key: run[2]["progress"]["step"] for key, run in runs.items()}
    turns = {key: updates[key]*run[2]["signature"]["batch"] for key, run in runs.items()}
    fields = dict(updates_by_model=updates, turns_by_model=turns)
    if len(set(turns.values())) == 1:
        fields["fixed_turns"] = next(iter(turns.values()))
    return fields


def batch_signatures():
    """Compare the original eight-turn run with the two accumulation runs."""
    from .accumulation import BATCHES, signature
    key = "overlap-matched-64-2304"
    ref = signatures(STEPS)[key]
    out = {key: ref}
    for b in BATCHES:
        spec = dict(ref, release=ACCUMULATION, **signature(b))
        out[f"overlap-matched-64-b{b}-{spec['steps']}"] = spec
    return out


def depth_signatures(plan):
    """Only vary depth after selecting a final two-layer recipe."""
    from .capacity import key_for, winner
    name = winner(plan)
    options = signatures(STEPS)
    if name not in options:
        options.update(signatures(STEPS, repeated=True))
    control = options[name]
    candidate = dict(control, release=DEPTH, capacity=plan, model=asdict(Config(layers=4)),
                     sampler="matched", chunk=64, selection=FEATURES, gpu="A6000|l40|l40s")
    return {name: control, key_for(name): candidate}


def depth_pair(panel, selection_replay, rows, revisions):
    """The same checkpoint must qualify in both the selection and timing replays."""
    from .capacity import choose, winner
    plan = choose(panel, selection_replay)
    name = winner(plan)
    if revisions.get(name) != plan["weights"]:
        raise ValueError("Changed two-layer control after recipe selection")
    before = load([panel, selection_replay])
    def discrete(row):
        metrics = row["models"][name]
        return (row["id"], metrics["hits"], metrics["base_hits"], metrics["forced"], metrics["same_first"])

    if [discrete(r) for r in rows] != [discrete(r) for r in before]:
        raise ValueError("The two replays disagree on the selected checkpoint")
    return depth_signatures(plan)


def training_set(folders, panel, replay, *, selection_replay=None):
    """Verify the evidence before allocating a timing graph to each released state."""
    if sha_file(panel/"complete.json") != FEATURES:
        raise ValueError("Use the pinned validation panel")
    rows = load([panel, replay])
    if len(rows) != 384 or sum(r["panel"] == "selection" for r in rows) != 128:
        raise ValueError("Missing selection or additional validation rows")
    revisions = read(replay/"complete.json")["revisions"]
    step = read(folders[0]/"trained.json")["signature"]["limit"]
    by_turn = selection_replay is None and revisions.keys() == batch_signatures().keys()
    transfer = "overlap-assistant-512-deepspec-360" in revisions
    if transfer:
        if selection_replay is not None:
            raise ValueError("Separate the ten-pass transfer from the depth comparison")
        specs = transfer_signatures()
        step = None
    elif by_turn:
        specs = batch_signatures()
        step = None
    elif selection_replay is not None:
        if step != STEPS or len(folders) != 2:
            raise ValueError("Match the two final depth checkpoints")
        specs = depth_pair(panel, selection_replay, rows, revisions)
    else:
        specs = signatures(step, wide_control=len(folders) in (5, 6), detached=len(folders)==6,
                           repeated=step == STEPS and len(folders)==4)
    if revisions.keys() != specs.keys() or len(folders) != len(specs):
        raise ValueError("Unpaired validation runs")
    by_hash = {digest(sig): name for name, sig in specs.items()}
    runs = {}
    for folder in folders:
        meta = read(folder/"trained.json")
        progress = meta["progress"]
        name = by_hash.get(digest(meta["signature"]))
        limit = meta["signature"]["limit"]
        if not name or name in runs or progress["step"] != limit or progress["validated"] != limit:
            raise ValueError("Duplicate, changed or unfinished training run")
        if selection_replay is not None:
            from .capacity import check_progress
            check_progress(next(iter(specs)), progress)
        if by_turn:
            if "update_by" in specs[name]:
                from .accumulation import check_counts
                check_counts(specs[name], progress)
            else:
                from .capacity import check_progress
                check_progress(name, progress)
        if transfer:
            if "transfer" in specs[name]:
                if (progress.get("tokens", 0) <= 0 or not 184320 <= progress.get("anchors", 0) <= 184320*512
                        or not progress["anchors"] <= progress["rows"] <= 7*progress["anchors"]):
                    raise ValueError("Invalid ten-pass supervision counts")
            else:
                from .capacity import check_progress
                check_progress(name, progress)
        if "revisit" in specs[name]:
            check_pass(progress, BATCH)
        ck = folder/("fixed-0256.pt" if step == 256 else "last.pt")
        if sha_file(ck) != revisions[name]:
            raise ValueError("The timed weights must match the validation replay")
        runs[name] = ck, revisions[name], meta
    if selection_replay is not None or by_turn:
        totals = {run[2]["progress"]["tokens"] for run in runs.values()}
        if len(totals) != 1 or min(totals) <= 0:
            raise ValueError("Training runs consumed different numbers of tokens")
    return step, {"compact-"+name: runs[name] for name in specs}


def load_trained(key, run, device="cuda"):
    ck, checksum, meta = run
    name, model, observed = read_compact(ck, receipt=meta)
    if key != "compact-"+name or observed != checksum:
        raise ValueError("Checkpoint changed after validation")
    return model.to(device), observed
