"""Batch Qwen attention for independent 32-row trees with shared projections."""
from copy import copy
from functools import partial

import torch

from .paired_qwen import PairedQwen


def _grouped(storage, meta):
    if any(block.key[1:] != (32, True) for _, block, _ in meta):
        raise ValueError("Grouped attention requires a 32-row tree for each request")
    from .private_kernels import attend

    owners = tuple(block.owner for _, block, _ in meta)
    slots = torch.cat([block.slots for _, block, _ in meta])
    positions, cos, sin, route = zip(*(args for _, _, args in meta), strict=True)
    positions, route = torch.cat(positions), torch.cat(route)
    cos, sin = torch.cat(cos, 2), torch.cat(sin, 2)

    def layer(i, attn, q, k, v):
        key, value = storage[:, i].unbind(1)
        return attend(q, k, v, attn, cos, sin, slots, key, value, positions, route, owners)
    return layer


def pair(net, capacity):
    """Build both verifiers before graph capture. Replay them sequentially."""
    baseline = PairedQwen(net, capacity, fixed=True, owners=4, row_limit=128)
    if baseline.graphs or any(bank.graphs or bank.tree_graph is not None or bank.routed_graphs
                              for bank in baseline.banks):
        raise ValueError("Consolidate the private banks before graph capture")

    # Prefill, compaction and both verifiers must write the same physical rows.
    storage = torch.stack([bank.storage for bank in baseline.banks])
    for bank, view in zip(baseline.banks, storage.unbind(0), strict=True):
        bank.uniform_norm = bank.uniform_silu = True
        bank.storage = view
        bank.bank = {i: row.unbind(0) for i, row in enumerate(view.unbind(0))}

    grouped = copy(baseline)
    grouped.graphs = {}
    grouped.grouped_attention = partial(_grouped, storage)
    return baseline, grouped
