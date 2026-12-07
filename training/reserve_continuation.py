"""Validate an explicit continuation from an immutable model and optimizer checkpoint."""
import hashlib
import json
from pathlib import Path
import re

import torch

from .candidate_retention import sha_file


# A fork changes the objective and the local schedule. These identities remain
# fixed for the controlled continuation comparison.
COMPATIBLE_FIELDS = (
    "purpose", "config", "teacher_revision", "rows_sha256", "validation_sha256",
    "runtime", "seed", "accumulation", "lr", "weight_decay", "clip",
    "max_new_tokens", "decode", "temperature", "validation_prompts",
    "screened_export", "training_eligibility", "rollout_validation_eligibility",
    "stochastic_target", "stochastic_proposal",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def residual_config(config):
    """Read historical checkpoints that predate the optional conditional head."""
    return {"prefix_residual": "none", "prefix_residual_width": 128, **config}


def optimizer_parameters(model, residual_lr):
    if residual_lr is None:
        return model.parameters()
    new = list(model.head.prefix_residual.parameters())
    new_ids = {id(p) for p in new}
    shared = [p for p in model.parameters() if id(p) not in new_ids]
    return [{"params": shared, "name": "shared"},
            {"params": new, "name": "prefix_residual", "lr": residual_lr}]


def restore_parent(model, optimizer, parent, add_residual):
    if not add_residual:
        model.load_state_dict(parent["model"])
        optimizer.load_state_dict(parent["optimizer"])
        return

    # The historical trainer passed model.parameters() to a single AdamW group.
    # Its state_dict contains only parameters. Keep its saved order when mapping
    # optimizer IDs, even if the child module registers parameters in a new order.
    old_weights = parent["model"]
    old_names = list(old_weights)
    named = dict(model.named_parameters())
    added = {name for name in named if name.startswith("head.prefix_residual.")}
    if not added or set(old_names) != named.keys() - added:
        raise ValueError("Parent parameter names do not match the unchanged drafter")
    for name, value in old_weights.items():
        if value.shape != named[name].shape or value.dtype != named[name].dtype:
            raise ValueError(f"Incompatible parent parameter: {name}")
    old_opt = parent["optimizer"]
    new_groups = optimizer.state_dict()["param_groups"]
    if len(old_opt["param_groups"]) != 1:
        raise ValueError("Residual transfer requires the original single parent AdamW group")
    old_group = old_opt["param_groups"][0]
    old_ids = old_group["params"]
    if len(old_ids) != len(old_names) or len(set(old_ids)) != len(old_ids):
        raise ValueError("Parent AdamW parameter IDs do not match the saved model")
    if set(old_opt["state"]) - set(old_ids):
        raise ValueError("Parent AdamW contains an unknown parameter ID")
    name_by_parameter = {id(p): name for name, p in named.items()}
    new_by_name = {name_by_parameter[id(p)]: idx
                   for group, saved in zip(optimizer.param_groups, new_groups, strict=True)
                   for p, idx in zip(group["params"], saved["params"], strict=True)}
    if new_by_name.keys() != named.keys():
        raise ValueError("Child AdamW groups do not cover every drafter parameter")
    state = {}
    for name, old_id in zip(old_names, old_ids, strict=True):
        if old_id in old_opt["state"]:
            moments = old_opt["state"][old_id]
            if "step" not in moments or any(key not in moments or moments[key].shape != named[name].shape
                                             for key in ("exp_avg", "exp_avg_sq")):
                raise ValueError(f"Incompatible parent AdamW moments: {name}")
            state[new_by_name[name]] = moments
    missing, unexpected = model.load_state_dict(old_weights, strict=False)
    if set(missing) != added or unexpected:
        raise ValueError("Residual transfer changed the parent model layout")
    for group in new_groups:
        if group.get("name") != "prefix_residual":
            group.update({key: value for key, value in old_group.items()
                          if key not in {"params", "param_names", "name"}})
    optimizer.load_state_dict({"state": state, "param_groups": new_groups})


def next_cursor(signature, completed):
    """Return the first turn exposure after the parent's durable update."""
    accumulation = signature["accumulation"]
    if "continuation" in signature:
        return signature["continuation"]["data_cursor_start"] + completed * accumulation
    warmup = signature["warmup_steps"]
    start = signature.get("joint_cursor_start_step")
    mapped = start + completed - warmup if completed >= warmup and start is not None else completed
    return mapped * accumulation


def inspect_parent(path, expected_sha, signature, allowed_source_changes, run_dir):
    """Load a pinned parent and return its record plus serializable provenance.

    Changed or added source files require their exact names on the command line.
    The parent and child hashes remain in the new experiment signature. Model
    code and immutable training identities still require exact compatibility.
    """
    path, run_dir = Path(path).resolve(), Path(run_dir).resolve()
    if path.parent == run_dir or run_dir in path.parents:
        raise ValueError("A continuation requires a separate output directory")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha or "") or sha_file(path) != expected_sha:
        raise ValueError("The parent checkpoint does not match --fork-sha256")
    parent = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(parent, dict) or not all(key in parent for key in ("signature", "model", "optimizer")):
        raise ValueError("A continuation requires the model and complete optimizer checkpoint")
    old = parent["signature"]
    old_stage, stage = old.get("curriculum", "legacy"), signature.get("curriculum", "legacy")
    if (old_stage == "legacy") != (stage == "legacy") or old_stage == "mixed_b" and stage == "mixed_a":
        raise ValueError("The requested curriculum stage does not follow the parent training history")
    completed = parent.get("completed_steps")
    if type(completed) is not int or completed < 1 or completed != old["warmup_steps"] + old["joint_steps"]:
        raise ValueError("The parent must be a completed training run")
    if parent.get("pending_validation") is not None:
        raise ValueError("The parent still has pending validation")
    if old.get("purpose") != "study" or signature.get("purpose") != "study":
        raise ValueError("Controlled continuations require study runs")
    if signature["warmup_steps"] != 0 or signature.get("joint_cursor_start_step") is not None:
        raise ValueError("A continuation starts in joint training with its inherited data cursor")
    old_config, new_config = old.get("config"), signature.get("config")
    add_residual = False
    if isinstance(old_config, dict) and isinstance(new_config, dict):
        old_config, new_config = residual_config(old_config), residual_config(new_config)
        add_residual = (old_config["prefix_residual"] == "none"
                        and new_config["prefix_residual"] in {"conditioned", "anchor_control"})
        if add_residual:
            old_config.update(prefix_residual=new_config["prefix_residual"],
                              prefix_residual_width=new_config["prefix_residual_width"])
    adapt_batch = (add_residual and signature.get("head_only_steps", 0) > 0
                   and old.get("accumulation") == 512 and signature.get("accumulation") == 64)
    if not add_residual and old.get("residual_lr") != signature.get("residual_lr"):
        raise ValueError("The continuation changes its parent residual learning rate")
    for key in COMPATIBLE_FIELDS:
        left, right = (old_config, new_config) if key == "config" else (old.get(key), signature.get(key))
        if key == "accumulation" and adapt_batch:
            continue
        if key not in old or key not in signature or canonical(left) != canonical(right):
            raise ValueError(f"The continuation changes the parent {key}")
    old_sources, new_sources = old["source_sha256"], signature["source_sha256"]
    changes = {name: {"parent": old_sources.get(name), "continuation": new_sources.get(name)}
               for name in sorted(old_sources.keys() | new_sources.keys())
               if old_sources.get(name) != new_sources.get(name)}
    if not add_residual and old_sources.get("reserve_b.py") != new_sources.get("reserve_b.py"):
        raise ValueError("The continuation changes the drafter implementation")
    declared = set(allowed_source_changes)
    if len(declared) != len(allowed_source_changes) or declared != set(changes):
        raise ValueError(f"Declare exactly the changed source names with --fork-source-change: {sorted(changes)}")
    if any(name not in new_sources for name in old_sources):
        raise ValueError("The continuation removes a recorded training source")
    groups = parent["optimizer"].get("param_groups", [])
    if not groups or not parent["optimizer"].get("state"):
        raise ValueError("The parent lacks initialized AdamW optimizer state")
    parent_global = parent.get("global_completed_steps", old.get("continuation", {}).get("parent_global_steps", 0) + completed)
    expected_lr = signature["lr"] if old_stage == "legacy" else signature["lr"] * min(parent_global / 16, 1.)
    for group in groups:
        group_lr = old.get("residual_lr") if group.get("name") == "prefix_residual" else expected_lr
        if (group.get("lr") != group_lr or group.get("weight_decay") != signature["weight_decay"]
                or tuple(group.get("betas", ())) != (.9, .95)):
            raise ValueError("Parent AdamW settings differ from the continuation recipe")
    provenance = {
        "parent_checkpoint": str(path), "parent_checkpoint_sha256": expected_sha,
        "parent_local_steps": completed, "parent_global_steps": parent_global,
        "parent_signature": json.loads(canonical(old)),
        "parent_signature_sha256": hashlib.sha256(canonical(old).encode()).hexdigest(),
        "source_changes": changes, "model_transfer": "exact state_dict",
        "optimizer_transfer": "complete AdamW state including moments and parameter steps",
        "parent_joint_loss": old.get("joint_loss", "reached"),
        "joint_loss": signature["joint_loss"], "data_cursor_start": next_cursor(old, completed),
        "rng_policy": "per-turn generator seed and cut derive from inherited absolute data cursor",
    }
    if add_residual:
        provenance.update(added_prefix_residual=True,
                          model_transfer="exact shared parameters plus zero-output prefix residual",
                          optimizer_transfer="shared AdamW states by name; added parameters start fresh")
        provenance["adaptation_settings"] = {"parent_effective_batch": old["accumulation"],
                                             "child_effective_batch": signature["accumulation"],
                                             "shared_lr": signature["lr"],
                                             "residual_lr": signature.get("residual_lr") or signature["lr"]}
    return parent, provenance


def training_cursor(signature, step, micro):
    """Resolve a local continuation update to the shared absolute turn cursor."""
    return signature["continuation"]["data_cursor_start"] + step * signature["accumulation"] + micro
