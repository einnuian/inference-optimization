"""Qualify the two grouped draft implementations before timing a complete queue."""
from __future__ import annotations

import math
import time

import torch

from .draft_replay import Group, subsets
from .group_parity import Observe
from .paired_parity import repeat
from .slot_decode import SHORT
from .slot_parity import LENGTHS


class Singles(Group):
    """Stage all owners together and replay the control graph once per owner."""

    def __init__(self, individual):
        super().__init__(individual.states, shared=False, fixed=True)
        if individual.shared or set(individual.graphs) != set(subsets()):
            raise ValueError("Missing fixed-kernel control")
        self.graphs = individual.graphs

    def replay(self, key):
        single = super().replay
        return tuple(single((i,))[0] for i in key)


def same(result, other):
    ids, tree = result
    tokens, check = other
    return torch.equal(ids, tokens) and all(torch.equal(getattr(tree, f), getattr(check, f))
                                            for f in ("parent", "lane", "depth", "visible"))


def validate(info):
    expected = [(c, i, len(key), LENGTHS[i]) for c, key in enumerate(subsets(), 1) for i in key]
    entries = info["arithmetic"]
    if [(r["call"], r["owner"], r["active"], r["prefix"]) for r in entries] != expected:
        raise ValueError("Missing or changed active group, request or prefix")
    for r in entries:
        if (r["scores"] != 15*151936 or any(r[k] != 0 for k in ("max_error", "mean_error", "different"))
                or r["same_top16_rows"] != 15 or r["same_first_choice"] != 15
                or any(r[k] != 1 for k in ("same_structure", "same_ids", "same_tree"))
                or r["same_singles"] is not True or r["same_captured"] is not True or r["same_eager"] is not True
                or type(r["same_original"]) is not bool):
            raise ValueError("Grouped draft changed a fixed-kernel result")
    for key in ("individual", "shared"):
        record = info[key]
        if (record["captures"] != 15 or not math.isfinite(record["seconds"]) or record["seconds"] <= 0
                or type(record["extra_bytes"]) is not int or record["extra_bytes"] <= 0):
            raise ValueError("Missing graph costs")


@torch.inference_mode()
def check(engine, drafts, prompts):
    """All 15 groups draw their features from the same four private prefill passes."""
    states = drafts[SHORT]
    info = {}
    for name in ("individual", "shared"):
        group = Group(states, shared=name == "shared", fixed=True)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        t = time.perf_counter()
        group.capture()
        torch.cuda.synchronize()
        info[name] = dict(captures=len(group.graphs), seconds=time.perf_counter()-t,
                          extra_bytes=torch.cuda.memory_allocated()-before)
        drafts[name] = group
    drafts["separate"] = Singles(drafts["individual"])
    refs = []
    for j, (d, bank, n) in enumerate(zip(states, engine.banks, LENGTHS, strict=True)):
        tokens = repeat(prompts[j % len(prompts)], n+1)
        pos = bank.all_pos[None]
        prefill = bank(tokens[:, :n], pos[:, :n], bank.make_cache(), True, True, logits_to_keep=1)
        tokens[:, n] = prefill.logits[:, -1].argmax(-1)
        d.begin(tokens, prefill, pos, n)
        proposal, _ = d.propose(tokens, n)
        refs.append((proposal.ids, d.refiner.tree))
    observer = Observe(states, fixed=True)
    for key in subsets():
        eager = observer.replay(key)
        singles = drafts["separate"].replay(key)
        control = drafts["individual"].replay(key)
        packed = drafts["shared"].replay(key)
        for row, j, a, b, c, d in zip(observer.rows[-len(key):], key, eager, control, packed, singles, strict=True):
            row.update(same_eager=same(a, c), same_captured=same(b, c), same_singles=same(d, c),
                       same_original=same(refs[j], c))
    info["arithmetic"] = observer.rows
    validate(info)
    return info
