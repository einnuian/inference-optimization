"""Prepare only the shapes needed for one or four requests at a fixed width."""
from itertools import combinations
from types import SimpleNamespace

import torch

CAPACITY = 2496
LAYOUTS = ((1, False), (8, False), (16, False), (24, False), (32, False), (32, True))
SWITCH_LAYOUTS = ((1, False), (32, False)) + tuple((n, True) for n in (8, 16, 32, 48, 64))


def shapes(engine, width, tree, *, switching=False):
    allowed = SWITCH_LAYOUTS if switching else LAYOUTS
    if ((width, tree) not in allowed or type(tree) is not bool or type(width) is not int or
            len(engine.banks) != 4 or engine.row_limit != 128):
        raise ValueError("Unregistered verification dimensions")
    device = engine.banks[0].all_pos.device
    depth = torch.arange(1, width, device=device)[None]
    path = SimpleNamespace(depth=depth, visible=depth[:, None] <= depth[:, :, None]) if tree else None
    for size in range(1, min(4, engine.row_limit//width)+1):
        for indices in combinations(range(4), size):
            yield [engine.block(i, torch.zeros(1, width, device=device, dtype=torch.long), 1, path)
                   for i in indices]
