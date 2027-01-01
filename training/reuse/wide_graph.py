"""Test 128-row Qwen projections while each request retains its own attention."""
from copy import copy
from functools import partial

import torch

from . import packet_checks, private_checks, private_graph, tile_graph
from .packet_layout import CAPACITY
from .paired_qwen import PairedQwen

PROGRAM = "golem-wide-v1"
COMPONENTS = True
VARIANTS = ("baseline", "wide")


def _capture(net):
    from .matmul import linear

    baseline = PairedQwen(net, CAPACITY, fixed=True, owners=4, row_limit=128)
    for bank in baseline.banks:
        bank.uniform_norm = bank.uniform_silu = True
    wide = copy(baseline)
    wide.graphs = {}
    project = partial(linear, wide=True)
    wide.projection = lambda: project
    private_graph.capture_trees(baseline, wide, shared_owners=2)
    return {"baseline": baseline, "wide": wide}


def validate(checks):
    expected = {name: private_graph.expected_products() for name in VARIANTS}
    private_graph.validate_checks(checks, VARIANTS, expected)


@torch.inference_mode()
def prepare(root, data, net, warm, eos):
    if len(warm) != 4:
        raise ValueError("Expected four warmup prompts")
    engines = _capture(net)
    checks = dict(capture_peak_bytes=torch.cuda.max_memory_allocated(), products={})
    for name, engine in engines.items():
        # Exercise the captured projection on matching inputs, including the 65-row boundary.
        device = engine.banks[0].all_pos.device
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            checks["products"][name] = packet_checks.products(engine, linear=engine.projection())
    checks["groups"] = private_checks.challenges(engines["baseline"], engines["wide"], warm)
    drafts = tile_graph.capture_drafts(root, data, net)
    checks["warm"] = tile_graph._warmup(engines, drafts, warm, eos)
    validate(checks)
    return engines, drafts, checks
