"""Qualify both projection schedules on Golem's four private request histories."""

from copy import copy
from functools import partial
from pathlib import Path
import re

import torch

from . import packet_checks
from .artifacts import digest
from .golem_study import WEIGHTS
from .graphdraft import GraphTree
from .packet_decode import generate
from .packet_layout import CAPACITY, shapes
from .packet_system import DEEP
from .paired_qwen import PairedQwen
from .rivals import load_rival

TREE = (32, True)
SERIAL = (1, False)
PROGRAM = "golem-tiles-v1"
COMPONENTS = False
VARIANTS = ("baseline", "interleaved")


def interleaved(baseline):
    return alternate(baseline, wide=False)


def alternate(baseline, *, wide):
    """Share the captured graphs for one and two owners with the new schedule."""
    from .matmul import linear

    candidate = copy(baseline)
    candidate.banks = [copy(bank) for bank in baseline.banks]
    for bank in candidate.banks:
        bank.linear = partial(linear, wide=True) if wide else partial(linear, interleave=True)
    candidate.graphs = {}
    for blocks in shapes(baseline, *TREE):
        if len(blocks) <= 2:
            # Both schedules use the same kernel up to 64 rows. Replay is sequential.
            key = tuple(block.key for block in blocks)
            candidate.graphs[key] = baseline.graphs[key]
        else:
            candidate.capture(blocks)
    return candidate


def _capture(net):
    baseline = PairedQwen(net, CAPACITY, fixed=True, owners=4, row_limit=128)
    for bank in baseline.banks:
        bank.uniform_norm = bank.uniform_silu = True
    for blocks in shapes(baseline, *TREE):
        baseline.capture(blocks)
    candidate = interleaved(baseline)
    baseline.capture(next(shapes(baseline, *SERIAL)))
    return {"baseline": baseline, "interleaved": candidate}


def _warmup(engines, drafts, warm, eos):
    serial = []
    for prompt in warm:
        ((ids, _),), _ = generate(engines["baseline"], [prompt], [None], SERIAL, 64, eos, audit=True)
        serial.append(ids)
    hashes = {"serial": digest(serial)}
    reference = None
    for name, engine in engines.items():
        batch, _ = generate(engine, warm, drafts, TREE, 64, eos, audit=True)
        answers = [ids for ids, _ in batch]
        if answers != serial or (reference is not None and reference != batch):
            raise ArithmeticError("Warmup changed tokens, advances or proposal trees")
        hashes[name] = dict(ids=digest(answers), path=digest(batch))
        reference = batch
    return hashes


def validate(checks):
    """Check the recorded projection coverage, verifier parity and audited warmup on CPU."""
    expected = [[label, rows, *weight]
                for label, weight in zip(packet_checks.PRODUCTS, WEIGHTS, strict=True)
                for rows in (65, 96, 128)]
    if (set(checks) != {"groups", "products", "warm"}
            or any(set(checks[key]) != set(VARIANTS) for key in ("groups", "products"))):
        raise ValueError("Expected qualification for both projection schedules")
    for name in VARIANTS:
        if checks["products"][name] != expected:
            raise ValueError("Incomplete projection qualification")
        rows = checks["groups"][name]
        packet_checks.validate(rows, (TREE,))
        if any(r["routed"] is not True or r["identical_cache"] is not True
               or r["identical_logits"] is not True for r in rows):
            raise ValueError("Expected explicit tree, cache and logit checks")
    validate_warm(checks["warm"], VARIANTS)


def validate_warm(warm, variants):
    if (set(warm) != {"serial", *variants}
            or warm["baseline"] != warm[variants[1]]
            or set(warm["baseline"]) != {"ids", "path"}
            or warm["serial"] != warm["baseline"]["ids"]
            or any(type(h) is not str or not re.fullmatch("[0-9a-f]{64}", h)
                   for h in warm["baseline"].values())):
        raise ValueError("Warmup requires identical serial tokens and matching tree paths")


def capture_drafts(root, data, net):
    parts, revision = load_rival(root, "dspine", net)
    if revision != Path(data["paths"]["dspine"]).name:
        raise ValueError("Changed DSpine revision")
    drafts = [GraphTree(parts, "dspine", DEEP, net, CAPACITY) for _ in range(4)]
    for draft in drafts:
        draft.capture()
    return drafts


@torch.inference_mode()
def prepare(root, data, net, warm, eos):
    if len(warm) != 4:
        raise ValueError("Expected four warmup prompts")
    engines = _capture(net)
    checks = dict(products={}, groups={})
    for name, engine in engines.items():
        # Replay the same random projection inputs under each schedule.
        device = engine.banks[0].all_pos.device
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            checks["products"][name] = packet_checks.products(engine)
        # Poison the singleton writes too. Each prefill ends just before this slice.
        for bank, start in zip(engine.banks, packet_checks.LENGTHS, strict=True):
            bank.storage[..., start:start+TREE[0], :].fill_(float("nan"))
        checks["groups"][name] = packet_checks.challenges(engine, warm, (TREE,))
    drafts = capture_drafts(root, data, net)
    checks["warm"] = _warmup(engines, drafts, warm, eos)
    validate(checks)
    return engines, drafts, checks
