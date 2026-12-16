"""Freeze the DSpine selection contrasts and Compact training cohorts."""
from __future__ import annotations

from copy import copy

import torch

from ..candidate_retention import sha_file
from . import history_benchmark as history
from .artifacts import read, resolve
from .best import audit
from .diagnostic import read_compact
from .graphdraft import FRONTIER, GRID_CHAIN, HORIZONS, LINEAR, prepare
from .pilot import load_model
from . import rank31
from . import pool_gpu
from .retrieval_benchmark import FULL, checkpoint
from .verify_latency import require_equal

SERIAL = "target/serial"
TREE = "graph-tree-best-d7-w31-flex-shared"
BRANCH = TREE.replace("-flex", "-branch-flex")
SUFFIX = TREE.replace("-flex", "-suffix-flex")
BEST = {
    "graph-tree-best31-flex-shared": 15,
    "graph-tree-best31-d23-flex-shared": 23,
    "graph-tree-best31-d31-first31-flex-shared": 31,
}
CUT = {f"graph-tree-best31-d31-first{d}-flex-shared": d for d in (15, 23)}
SEARCH = FRONTIER | BEST | CUT
PADDED = {p+"-padded": p for p, d in (LINEAR | GRID_CHAIN).items() if d < 31}
DSPINE = (*LINEAR, *GRID_CHAIN, *SEARCH, *PADDED)
LOCAL = {"local-dspark": "dspark", "local-dflash": "dflash-deepspec"}
FIXED = {2304: "5de029c9233abb993dfb748fe6b4f83f6e288ab6f3ca758196ea6257c509fa95",
         4608: "62a9709a27d625c4c318cf971869a4da0835982e369c558200ebbb84cc06d9d9"}
PLAIN = "0b9a8716dbd2559618bc1c7445b450b81331f6db"
DENSE = "00e370071a67a9b607a9a2fdb9e9bc922e4e5c37"
DENSE_SHA = "45706981f75f2e6d2ee3dff7c084a3ea9da6360c73909b976c8334c136edfb34"
MATCH = {**dict.fromkeys(LOCAL, ("graph-7",)), "matched-2304": ("graph-7",),
         "matched-4608": ("graph-7", TREE, BRANCH, SUFFIX),
         "read-64": ("graph-7", TREE), "plain-512": ("graph-7", TREE)}
FACTORIAL = {f"{variant}-{n}": ("graph-7", TREE)
             for n in (64, 512) for variant in ("plain", "read", "adapter")}
UPDATES = {key: ("graph-7", TREE) for key in
           ("matched-2304", "control-36", "matched-4608", "control-72")}
COHORTS = {"p1": MATCH, "p2": {"dspine": DSPINE}, "p3": FACTORIAL, "updates": UPDATES}


COHORTS["rank31"] = {"dspine": rank31.POLICIES}
COHORTS["pool31"] = pool_gpu.STUDY


def names(design):
    return [SERIAL] + [f"{key}/{p}" for key, arms in COHORTS[design].items() for p in arms]


def location(args, key):
    """Return a local path, the expected family and a pinned weight digest."""
    study = args.root/"research-reuse-dec12"
    if key in LOCAL:
        path, sha = resolve(args.root, key)
        return path, LOCAL[key], sha
    if key.startswith("control-"):
        from .update_records import history as check_updates
        if key not in UPDATES or not args.control:
            raise ValueError("Supply the complete 72-update run")
        step = int(key.split("-")[1])
        receipt = read(args.control/"trained.json")
        check_updates(args.control, receipt)
        path = args.control/f"fixed-{step:04d}.pt"
        return path, f"prefix-control512-{step}", receipt["epoch_files"][str(step)]
    if key.startswith("matched-"):
        step = int(key.split("-")[1])
        receipt = read(args.match/"trained.json")
        spec = receipt["signature"]
        meta = spec["matched_round1"]
        if (receipt["epoch_files"] != {str(s): h for s, h in FIXED.items()}
                or receipt["selected_sha256"] != FIXED[4608]
                or spec["order"] != meta["order_sha256"] or spec["limit"] != 4608
                or (meta["turns"], meta["distinct_replies"], meta["tokens"]) != (36864, 18614, 57695503)
                or (spec["anchors"], spec["seed"], spec["batch"]) != (64, 42, 8)
                or receipt["progress"]["validated"] != 4608):
            raise ValueError("Changed exposure or fixed checkpoints for the local comparison")
        for method, ref in meta["references"].items():
            original = args.root/"study-local-round1"/(method+"-s42")/"training-complete.json"
            if read(original)["checkpoint_sha256"] != ref:
                raise ValueError("Local training reference changed")
        return args.match/f"fixed-{step}.pt", f"prefix-{step}", FIXED[step]
    if key == "plain-512":
        folder = study/"training"/PLAIN/"prefix-matched-512"
        receipt = read(folder/"trained.json")
        from .train import check_prefix_counts
        check_prefix_counts(receipt["progress"])
        if receipt["selected_sha256"] != DENSE_SHA or receipt["progress"]["best"]["step"] != 2304:
            raise ValueError("Expected the final validated dense update")
        return folder/"selected.pt", "prefix-matched-512-2304", DENSE_SHA
    if key.endswith("-64"):
        return checkpoint(study, FULL, {"plain-64": "compact", "read-64": "compact-read",
                                        "adapter-64": "compact-adapter"}[key])
    variant = {"read-512": "same-row", "adapter-512": "adapter"}[key]
    folder = args.dense/DENSE/("prefix-matched-512-"+variant)
    receipt = read(folder/"trained.json")
    if (receipt["signature"]["release"] != DENSE or receipt["signature"]["continuation"] != variant
            or receipt["progress"]["validated"] != 2304):
        raise ValueError("Unexpected dense continuation run")
    return folder/"fixed-2304.pt", f"prefix-{variant}-512-2304", receipt["fixed_sha256"]


def students(args, design, *, load=False, device="cuda"):
    hashes, models = {}, {}
    for key in COHORTS[design]:
        if key == "dspine":
            continue
        path, name, expected = location(args, key)
        if key in LOCAL:
            if load:
                models[key] = load_model(path, key, device=device, disable_mmap=True)
        elif load:
            separate = key != "plain-64" and not key.startswith("matched-")
            receipt = read(path.parent/"trained.json") if separate else None
            actual, model, sha = read_compact(path, receipt=receipt)
            if (actual, sha) != (name, expected):
                raise ValueError(f"Unexpected update for {key}: {actual}")
            models[key] = model
        elif sha_file(path) != expected:
            raise ValueError(f"Changed checkpoint for {key}")
        hashes[key] = expected
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicated checkpoint")
    return hashes, models


def spine_graphs(weights, target, *, capture=True):
    drafts = prepare(weights, "dspine", (*LINEAR, *GRID_CHAIN, *SEARCH), target, capture=capture)
    # The runner serializes requests. The padded treatment reuses the exact
    # same draft graph and resets its history on every begin().
    for name, original in PADDED.items():
        draft = copy(drafts[original])
        draft.verify_rows = 32
        drafts[name] = draft
    return drafts


def check_ranked_ids(ids, expected, candidates):
    """The independent traversal returns CPU indices, including for CUDA inputs."""
    require_equal(ids.cpu(), expected.tokens(candidates.cpu()), "ranked proposal IDs")


def grid_checks(drafts, target, warm, *, ranking=False):
    checks = []
    policies = rank31.STUDY if ranking else (GRID_CHAIN | SEARCH)
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
        grids = {}
        for policy, depth in policies.items():
            draft = drafts[policy]
            width = 31 if ranking or policy in CUT else depth
            draft.begin(tokens, out, pos, n)
            block, _ = draft.propose(tokens, n)
            candidates, scores = draft.refiner.last_grid
            if (draft.width != width+1 or candidates.shape != (1, width, 16)
                    or scores.shape != (1, width, 16, 16) or not torch.isfinite(scores).all()):
                raise ValueError("Wrong or nonfinite grid")
            if policy in GRID_CHAIN:
                grids[width] = candidates.clone(), scores.clone()
                lane = 0
                chain = []
                choices = scores[0].argmax(-1).tolist()
                for i in range(width):
                    lane = choices[i][lane]
                    chain.append(candidates[0, i, lane].item())
                if block.ids.tolist() != [chain]:
                    raise ValueError("Incorrect greedy transitions")
            else:
                require_equal(candidates, grids[width][0], "shortlist at a common prefix")
                require_equal(scores, grids[width][1], "transition scores at a common prefix")
                actual = draft.refiner.tree
                logp = (rank31.reference_scores(policy, scores) if ranking else
                        scores[:, :depth].float().log_softmax(-1))
                expected = audit(actual, logp, four=policy in FRONTIER)
                check_ranked_ids(block.ids, expected, candidates)
                history.explicit(block.ids, actual)
            checks.append([j, policy, width, depth])
        if set(grids) != ({31} if ranking else set(HORIZONS)):
            raise ValueError("Missing chain control")
    return checks
