"""Expand Compact in blocks while isolating the inherited predictions."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn

from .compact import Compact
from .continuation import Continuation

WIDTHS = (7, 15, 23)
SEED = 20261216


def mask(width, window):
    """Earlier query blocks only see their own block and the blocks to its left.

    Query positions predict missing tokens from the committed history. A block
    can exchange those queries freely because it never receives a target label.
    """
    if width not in WIDTHS or window <= 0:
        raise ValueError("Require a registered horizon and positive history length")
    out = torch.ones(width, window+width, dtype=torch.bool)
    for cutoff in WIDTHS:
        if cutoff < width:
            out[:cutoff, window+cutoff:] = False
    return out[None, None]


def resize(model, width, *, nested=True):
    """Copy learned rows and draw each new row from the original initialization.

    The caller retains the original object. A shorter copy provides an inference
    control on the same trained parameters. A longer copy grows by one block.
    """
    if type(model) not in (Compact, Continuation) or type(nested) is not bool:
        raise ValueError("Expected a plain, retrieval or adapter Compact model")
    old = model.c.slots
    if (old not in WIDTHS or width not in WIDTHS or WIDTHS.index(width) > WIDTHS.index(old)+1
            or model.positions.shape != (old, model.c.width)):
        raise ValueError("Unregistered expansion or malformed learned positions")
    if old > 7 and (not hasattr(model, "slot_visibility") or
                    not torch.equal(model.slot_visibility.cpu(), mask(old, model.c.window))):
        raise ValueError("Restore the recorded visibility before changing the horizon")
    copy = deepcopy(model)
    copy.c = replace(model.c, slots=width)
    for layer in copy.mixers:
        layer.c = copy.c
    positions = model.positions.detach()
    if width > old:
        generator = torch.Generator().manual_seed(SEED+width)
        tail = torch.randn((width-old, copy.c.width), generator=generator)*.5
        rows = torch.cat([positions, tail.to(positions)], 0)
    else:
        rows = positions[:width].clone()
    copy.positions = nn.Parameter(rows, requires_grad=model.positions.requires_grad)
    if hasattr(copy, "slot_visibility"):
        del copy.slot_visibility
    if width > 7 and nested:
        visibility = mask(width, copy.c.window).to(positions.device)
        copy.register_buffer("slot_visibility", visibility, persistent=False)
    return copy


def restore(parent, width, state):
    """Reconstruct the exact visibility rule before loading the trained values."""
    model = resize(parent, width)
    expected = model.state_dict()
    if (state.keys() != expected.keys() or any(
            v.dtype != expected[k].dtype or v.shape != expected[k].shape or not torch.isfinite(v).all()
            for k, v in state.items())):
        raise ValueError("Checkpoint shape, precision or values changed")
    model.load_state_dict(state, strict=True)
    return model
