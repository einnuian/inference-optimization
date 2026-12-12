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
from .selection import FEATURES
from .train import BATCH, DATA_SHA, SEED, STEPS

ORDER = "ce679bf6e07fcb29e13e11d0150c41dc7aad4500c1753d5eae07e7fd124c2904"
PILOT = "fe87a3d5e11bd112d54303201dcc4ac45e433f57"
FULL = "369152f4cc06bcf50f180e8a278440eb92fe1a9a"
POLICIES = ("graph-7", "graph-tree-recursive-15-segments")


def signatures(step, *, wide_control=False, detached=False):
    """The early screen includes the authors' anchor rule. All final fits use matched starts."""
    if step not in (256, STEPS) or (wide_control and step != 256) or (detached and not wide_control):
        raise ValueError("Unregistered update")
    pilot = step == 256
    shared = dict(model=asdict(Config()), teacher=TARGET, data=DATA_SHA, seed=SEED, order=ORDER,
                  steps=STEPS, limit=step, batch=BATCH, torch="2.9.1+cu126")
    common = dict(shared, sampler="matched", selection=FEATURES, chunk=64,
                  release=PILOT if pilot else FULL, gpu="cpu" if pilot else "A6000|l40|l40s")
    control = common if pilot else dict(shared, release=PARENT, gpu="A6000")
    specs = {f"prefix-{step}": dict(control, mode="prefix", anchors=64)}
    for cap in (64, 512):
        specs[f"overlap-matched-{cap}-{step}"] = dict(common, mode="overlap", anchors=cap)
    if wide_control:
        specs["prefix-matched-512-256"] = dict(control, mode="prefix", anchors=512,
                                               release="d259a58dcc671131beb2ff7dba35a1c60bd4a1b3")
    if pilot:
        specs["overlap-assistant-512-256"] = dict(common, mode="overlap", anchors=512, sampler="assistant")
    if detached:
        specs["detached-matched-64-256"] = dict(common, mode="detached", anchors=64,
                                                release="80bf56b7466db374a808ba9164c7930b7f07c8cb")
    return specs


def training_set(folders, panel, replay):
    """Verify the evidence before allocating a timing graph to each released state."""
    if sha_file(panel/"complete.json") != FEATURES:
        raise ValueError("Use the pinned validation panel")
    rows = load([panel, replay])
    if len(rows) != 384 or sum(r["panel"] == "selection" for r in rows) != 128:
        raise ValueError("Missing selection or additional validation rows")
    revisions = read(replay/"complete.json")["revisions"]
    step = read(folders[0]/"trained.json")["signature"]["limit"]
    specs = signatures(step, wide_control=len(folders) in (5, 6), detached=len(folders) == 6)
    if revisions.keys() != specs.keys() or len(folders) != len(specs):
        raise ValueError("Unpaired validation runs")
    by_hash = {digest(sig): name for name, sig in specs.items()}
    runs = {}
    for folder in folders:
        meta = read(folder/"trained.json")
        progress = meta["progress"]
        name = by_hash.get(digest(meta["signature"]))
        if not name or name in runs or progress["step"] != step or progress["validated"] != step:
            raise ValueError("Duplicate, changed or unfinished training run")
        ck = folder/("fixed-0256.pt" if step == 256 else "last.pt")
        if sha_file(ck) != revisions[name]:
            raise ValueError("The timed weights must match the validation replay")
        runs[name] = ck, revisions[name], meta
    return step, {"compact-"+name: runs[name] for name in specs}


def load_trained(key, run, device="cuda"):
    ck, checksum, meta = run
    name, model, observed = read_compact(ck, receipt=meta)
    if key != "compact-"+name or observed != checksum:
        raise ValueError("Checkpoint changed after validation")
    return model.to(device), observed
