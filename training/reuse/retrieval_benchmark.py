"""Time the original Compact and matched training changes with the same verifier."""
from __future__ import annotations

import re

from ..candidate_retention import sha_file
from . import history_benchmark as history
from .artifacts import read
from .diagnostic import read_compact
from .spacing import verify_exposure
from .width_students import COHORTS

PILOT = "retrieval-256"
FULL = "retrieval-2304"
PROFILES = (PILOT, FULL, *COHORTS)
RULES = {k: v for k, v in history.RULES.items() if v[0] == 31}
POLICIES = ("native", "fresh", "graph-7", *RULES)
WIDTH_RULES = {k: v for k, v in history.RULES.items() if not v[1]}
WIDTH_POLICIES = ("native", "fresh", "graph-7", *WIDTH_RULES)
TRAIN = "9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4"
# Each pilot hash is recorded in the five-model paired comparison, job 14390027.
EARLY = {
    "compact": ("pilot/fe87a3d5e11bd112d54303201dcc4ac45e433f57/prefix-matched-64",
                "prefix-256", "02b8bce8e5f9bf646ef27bffeddcdb34aaf4a5123eb0eed05f736123031fcd53"),
    "compact-read": ("pilot/e9f164bf288a759e23ef4bf09e09c9fbf256e97e/prefix-matched-64-same-row",
                     "prefix-same-row-64-256", "c8861a7a4a06b8fdb24ca01e57502ef479e30906bb3c82043b6bfb30693f3bd4"),
    "compact-dense": ("pilot/d259a58dcc671131beb2ff7dba35a1c60bd4a1b3/prefix-matched-512",
                      "prefix-matched-512-256", "97ba9f58be8e611733b7dfdaa5f5026e1cf996b910e1d07fcd0243f9202228c7")}
LATE = {"compact": "prefix-2304", "compact-read": "prefix-same-row-64-2304",
        "compact-adapter": "prefix-adapter-64-2304"}


def arms(profile):
    if profile not in PROFILES:
        raise ValueError("Unknown training cohort")
    if profile in COHORTS:
        return COHORTS[profile]
    return EARLY if profile == PILOT else LATE


def policies(profile):
    return WIDTH_POLICIES if profile in COHORTS else POLICIES


def methods(profile):
    return [(key, p) for key in arms(profile) for p in policies(profile)]


def checkpoint(study, profile, key):
    """Bind each run to its exact checkpoint and common, fixed training exposure."""
    if profile == PILOT or profile in COHORTS:
        folder, name, sha = arms(profile)[key]
        return study/folder/"fixed-0256.pt", name, sha
    if profile != FULL:
        raise ValueError("Unknown training cohort")
    if key == "compact":
        return study/history.MODEL_PATH, LATE[key], history.CHECKPOINT
    rule = {"compact-read": "same-row", "compact-adapter": "adapter"}[key]
    folder = study/"training"/TRAIN/("prefix-matched-64-"+rule)
    receipt = read(folder/"trained.json")
    spec = receipt["signature"]
    verify_exposure(receipt["progress"])
    if (spec["release"] != TRAIN or spec["continuation"] != rule or spec["limit"] != 2304
            or receipt["progress"]["step"] != 2304 or receipt["progress"]["validated"] != 2304):
        raise ValueError("Changed training rule or validation update")
    return folder/"fixed-2304.pt", LATE[key], receipt["fixed_sha256"]


def validate_hashes(profile, hashes):
    if (set(hashes) != set(arms(profile)) or len(set(hashes.values())) != len(hashes)
            or any(not re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())):
        raise ValueError("Incomplete or duplicate training checkpoints")
    if profile != FULL and hashes != {k: v[-1] for k, v in arms(profile).items()}:
        raise ValueError("Pilot weights differ from the original replay")
    if profile == FULL and hashes["compact"] != history.CHECKPOINT:
        raise ValueError("Original Compact checkpoint changed")


def registered(root, profile):
    result = {}
    for key in arms(profile):
        path, _, expected = checkpoint(root/"research-reuse-dec12", profile, key)
        if sha_file(path) != expected:
            raise ValueError("Checkpoint differs from the training record")
        result[key] = expected
    validate_hashes(profile, result)
    return result


def bind(root, data, decoder, net, warm):
    profile = data["profile"]
    timings, checks = {}, {}
    hashes = data["students"]
    validate_hashes(profile, hashes)
    for key in arms(profile):
        path, name, expected = checkpoint(root/"research-reuse-dec12", profile, key)
        receipt = read(path.parent/"trained.json") if profile == FULL and key != "compact" else None
        actual, model, sha = read_compact(path, receipt=receipt)
        if (actual, sha) != (name, expected) or sha != hashes[key]:
            raise ValueError("Changed drafter, checkpoint or update")
        group, history_checks = prepare(model.cuda(), decoder, net, warm, capture=True, profile=profile)
        checks[key] = history_checks
        timings.update({(key, policy): runner for (_, policy), runner in group.items()})
    return timings, checks


def prepare(model, decoder, net, warm, *, capture, profile=PILOT):
    runners = history.methods_for(model, decoder, net, capture=capture, policies=policies(profile))
    if any(d.model is not model for _, d in runners.values()):
        raise ValueError("Policy changed drafter weights")
    if profile in COHORTS:
        return runners, check_width(runners, warm)
    return runners, history.checks(runners, warm, RULES)


def check_width(runners, warm):
    """A 15-node prefix must use the first 15 paths from the unmodified 31-node tree."""
    import torch
    from .artifacts import digest
    target, chain = runners["compact", "graph-7"]
    results = []
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        y = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        ids = torch.cat([prompt, y.logits[:, -1].argmax(-1, keepdim=True)], 1)
        trees = {}
        for name, (width, _) in WIDTH_RULES.items():
            model, draft = runners["compact", name]
            if model is not target or draft.model is not chain.model:
                raise ValueError("Changed model or verifier")
            draft.begin(ids, y, pos, n)
            proposal, _ = draft.propose(ids, n)
            trees[width] = history.explicit(proposal.ids, draft.refiner.tree)
        if len(trees[31]) != 31 or len(trees[15]) != 15 or trees[15] != trees[31][:15]:
            raise ValueError("Tree sizes have different search prefixes")
        results.append(dict(warm=j, small=digest(trees[15]), prefix=digest(trees[31][:15]),
                            large=digest(trees[31])))
    return results


def validate_checks(profile, checks):
    if set(checks) != set(arms(profile)):
        raise ValueError("Missing training comparison")
    for history_checks in checks.values():
        if profile in COHORTS:
            if ([r["warm"] for r in history_checks] != [0, 1]
                    or any(r["small"] != r["prefix"] or r["small"] == r["large"]
                           or not all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("small", "large"))
                           for r in history_checks)):
                raise ValueError("Incompatible tree prefixes")
        else:
            history.validate(history_checks, RULES)


def validate_records(records, profile, count):
    """Validate each live chain and tree against the ordinary controlled tokens."""
    for i in range(count):
        reference = records["target/serial"][0, i]["ids"]
        for key in arms(profile):
            for p in policies(profile):
                if p == "native":
                    continue
                pair = records[key+"/"+p]
                for r in (0, 1):
                    row = pair[r, i]
                    if row["ids"] != reference or records["target/serial"][r, i]["ids"] != reference:
                        raise ValueError("Controlled answer changed")
                    if not re.fullmatch("[0-9a-f]{64}", row.get("trace", "")):
                        raise ValueError("Missing proposal trace")
                    if any(row[field] != pair[0, i][field] for field in ("rounds", "accepted", "trace")):
                        raise ValueError("Changed proposal path across repeats")
            for r in (0, 1):
                a, b = (records[key+"/"+p][r, i] for p in ("fresh", "graph-7"))
                if any(a[f] != b[f] for f in ("rounds", "accepted", "trace")):
                    raise ValueError("Captured and eager chains diverged")
