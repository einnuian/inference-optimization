"""Rank existing transitions at a different temperature while keeping greedy Qwen."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    control: str
    depth: int
    nodes: int
    divisor: float


def registry():
    specs = {}
    for key, depths in (("dspark", (11, 15)), ("dspine", (15,))):
        for d in depths:
            for w in (15, 31):
                if key == "dspark":
                    base = f"graph-tree-best-d{d}-w{w}"
                else:
                    base = "graph-tree-best31" if w == 31 else "graph-tree-best"
                policy = base + "-flex-shared"
                for t in (1.0, 1.5, 2.0):
                    name = policy if t == 1 else f"{base}-t{int(10 * t)}-flex-shared"
                    specs[key, name] = Setting(policy, d, w, t)
    return specs


SETTINGS = registry()


def groups():
    def choices(model):
        return tuple(p for k, p in SETTINGS if k == model)

    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11", "graph-15", *choices("dspark"))),
        ("dflash-author", ("graph-15",)),
        ("dflash-deepspec", ("graph-7",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", *choices("dspine"))),
    ]


def check_scores(methods, warm, *, paired_subset=False):
    """Run each same-width family on identical prefill states before timing."""
    import torch
    from .best import audit

    active = {k for k, p in methods if (k, p) in SETTINGS and SETTINGS[k, p].divisor != 1.0}
    checks = []
    for (key, name), setting in SETTINGS.items():
        if key not in active or name != setting.control:
            continue
        arms = [(p, a) for (k, p), a in SETTINGS.items() if k == key and a.control == name]
        if paired_subset:
            arms = [(p, a) for p, a in arms if (key, p) in methods]
            if not arms:
                continue
            if name not in {p for p, _ in arms}:
                raise ValueError("Missing unit-temperature control")
        target, base = methods[key, name]
        for j, (_, prompt) in enumerate(warm):
            n = prompt.size(1)
            pos = target.all_pos[None]
            out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
            tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
            original = None
            for p, arm in arms:
                if (key, p) not in methods:
                    raise ValueError("Missing temperature variant")
                student, draft = methods[key, p]
                if student is not target or draft.model is not base.model:
                    raise ValueError("Temperature comparison changed weights")
                draft.begin(tokens, out, pos, n)
                block, _ = draft.propose(tokens, n)
                r = draft.refiner
                cand, logits = (r.grid.candidates, r.grid.scores) if key == "dspark" else r.last_grid
                if (
                    r.divisor != arm.divisor
                    or block.ids.shape != (1, arm.nodes)
                    or logits.shape != (1, arm.depth, 16, 16)
                    or not torch.equal(block.ids, r.tree.tokens(cand))
                ):
                    raise ValueError("Wrong tree or branch score divisor")
                if original is None:
                    original = cand.clone(), logits.clone()
                elif not torch.equal(cand, original[0]) or not torch.equal(logits, original[1]):
                    raise ValueError("Changing branch temperature changed the candidate table")
                audit(r.tree, (logits.float() / arm.divisor).log_softmax(-1))
                checks.append(
                    dict(key=key, policy=p, warm=j, nodes=arm.nodes, depth=arm.depth, divisor=arm.divisor)
                )
    return checks


def validate_checks(info, receipt):
    """Verify both warmups for all three temperatures in every family."""
    recorded = {(k, p) for k, arms in info["groups"] for p in arms}
    if "tree_temperature" not in info and not any(
        arm in recorded and v.divisor > 1 for arm, v in SETTINGS.items()
    ):
        return
    if (
        info.get("tree_temperature") != [1.0, 1.5, 2.0]
        or not info.get("interleaved")
        or not receipt.get("interleaved")
        or not {(k, p) for k, arms in groups() for p in arms} <= recorded
    ):
        raise ValueError("Missing paired temperature controls")
    expected = {(k, p, i) for k, p in SETTINGS for i in range(2)}
    for row in receipt.get("temperature_checks", []):
        key = row["key"], row["policy"], row["warm"]
        if key not in expected:
            raise ValueError("Duplicate or unregistered temperature check")
        expected.remove(key)
        spec = SETTINGS[key[:2]]
        if (row["depth"], row["nodes"], row["divisor"]) != (spec.depth, spec.nodes, spec.divisor):
            raise ValueError("Mismatched tree settings")
    if expected:
        raise ValueError("Incomplete temperature checks")
