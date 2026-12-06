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
    completed = parent.get("completed_steps")
    if type(completed) is not int or completed < 1 or completed != old["warmup_steps"] + old["joint_steps"]:
        raise ValueError("The parent must be a completed training run")
    if parent.get("pending_validation") is not None:
        raise ValueError("The parent still has pending validation")
    if old.get("purpose") != "study" or signature.get("purpose") != "study":
        raise ValueError("Controlled continuations require study runs")
    if signature["warmup_steps"] != 0 or signature.get("joint_cursor_start_step") is not None:
        raise ValueError("A continuation starts in joint training with its inherited data cursor")
    for key in COMPATIBLE_FIELDS:
        if key not in old or key not in signature or canonical(old[key]) != canonical(signature[key]):
            raise ValueError(f"The continuation changes the parent {key}")
    old_sources, new_sources = old["source_sha256"], signature["source_sha256"]
    changes = {name: {"parent": old_sources.get(name), "continuation": new_sources.get(name)}
               for name in sorted(old_sources.keys() | new_sources.keys())
               if old_sources.get(name) != new_sources.get(name)}
    if old_sources.get("reserve_b.py") != new_sources.get("reserve_b.py"):
        raise ValueError("The continuation changes the drafter implementation")
    declared = set(allowed_source_changes)
    if len(declared) != len(allowed_source_changes) or declared != set(changes):
        raise ValueError(f"Declare exactly the changed source names with --fork-source-change: {sorted(changes)}")
    if any(name not in new_sources for name in old_sources):
        raise ValueError("The continuation removes a recorded training source")
    groups = parent["optimizer"].get("param_groups", [])
    if not groups or not parent["optimizer"].get("state"):
        raise ValueError("The parent lacks initialized AdamW optimizer state")
    for group in groups:
        if (group.get("lr") != signature["lr"] or group.get("weight_decay") != signature["weight_decay"]
                or tuple(group.get("betas", ())) != (.9, .95)):
            raise ValueError("Parent AdamW settings differ from the continuation recipe")
    parent_global = parent.get("global_completed_steps", old.get("continuation", {}).get("parent_global_steps", 0) + completed)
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
    return parent, provenance


def training_cursor(signature, step, micro):
    """Resolve a local continuation update to the shared absolute turn cursor."""
    return signature["continuation"]["data_cursor_start"] + step * signature["accumulation"] + micro
