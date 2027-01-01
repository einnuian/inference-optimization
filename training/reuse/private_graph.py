"""Compare per-request and grouped attention on identical Golem trees."""
import torch

from . import packet_checks, private_checks, tile_graph
from .golem_study import WEIGHTS
from .packet_layout import CAPACITY, shapes
from .private_qwen import pair

PROGRAM = "golem-private-attention-v1"
COMPONENTS = True
VARIANTS = ("baseline", "grouped")


def _capture(net):
    baseline, grouped = pair(net, CAPACITY)
    trees = list(shapes(baseline, *tile_graph.TREE))
    full = trees[-1]
    trees.extend([full[i] for i in group] for group in private_checks.REORDERED)
    for blocks in trees:
        baseline.capture(blocks)
        if len(blocks) == 1:
            # The one-request tail uses the exact same graph in both timing passes.
            key = (blocks[0].key,)
            grouped.graphs[key] = baseline.graphs[key]
        else:
            grouped.capture(blocks)
    baseline.capture(next(shapes(baseline, *tile_graph.SERIAL)))
    return dict(zip(VARIANTS, (baseline, grouped), strict=True))


def validate(checks):
    expected = [[label, n, *weight]
                for label, weight in zip(packet_checks.PRODUCTS, WEIGHTS, strict=True)
                for n in (65, 96, 128)]
    if (set(checks) != {"products", "groups", "warm", "capture_peak_bytes"}
            or checks["products"] != expected or type(checks["capture_peak_bytes"]) is not int
            or checks["capture_peak_bytes"] <= 0):
        raise ValueError("Expected all shared projections and peak memory through graph capture")
    private_checks.validate(checks["groups"])
    tile_graph.validate_warm(checks["warm"], VARIANTS)


@torch.inference_mode()
def prepare(root, data, net, warm, eos):
    if len(warm) != 4:
        raise ValueError("Expected four warmup prompts")
    engines = _capture(net)
    checks = dict(capture_peak_bytes=torch.cuda.max_memory_allocated(),
                  products=packet_checks.products(engines["baseline"]),
                  groups=private_checks.challenges(engines["baseline"], engines["grouped"], warm))
    drafts = tile_graph.capture_drafts(root, data, net)
    checks["warm"] = tile_graph._warmup(engines, drafts, warm, eos)
    validate(checks)
    return engines, drafts, checks
