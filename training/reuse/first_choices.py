"""Hold the number of distinct first tokens fixed while changing the history read."""
from __future__ import annotations

import torch

from .best import reference
from .copy_tree import accepted


FIRST = (1, 2, 4, 8)
SIZES = (15, 31)


def reconstruct(tree, tokens):
    groups = []
    for parents, guesses in zip(tree.parent.tolist(), tree.tokens(tokens).tolist(), strict=True):
        history = [()]
        for i, (parent, token) in enumerate(zip(parents, guesses, strict=True), 1):
            if not 0 <= parent < i:
                raise ValueError("Missing parent")
            history.append(history[parent]+(token,))
        if len(set(history)) != len(history):
            raise ValueError("Duplicate tree node")
        groups.append(tuple(history[1:]))
    return groups


def choices(grid):
    """Allocate the top k roots, then greedily fill the remaining slots under those roots."""
    if grid.candidates.shape != (1, 7, 16) or grid.scores.shape != (1, 7, 16, 16):
        raise ValueError("Expected one seven-position transition table")
    logp = grid.scores.float().log_softmax(-1)
    ranking = logp[0, 0, 0].argsort(descending=True, stable=True)
    initial = grid.candidates[0, 0, ranking].tolist()
    if len(set(initial)) != 16:
        raise ValueError("Repeated first alternatives")
    tables = logp.repeat(1+len(FIRST), 1, 1, 1)
    for j, n in enumerate(FIRST, 1):
        # Work with the original edge scores. The removed paths cannot
        # compete. Renormalizing the remaining roots would add a constant
        # to every retained descendant, so no other score needs to change.
        tables[j, 0, 0, ranking[n:]] = torch.finfo(tables.dtype).min
    tree = reference(tables, max(SIZES))
    ranked = reconstruct(tree, grid.candidates.expand(len(tables), -1, -1))
    variants = {0: ranked[0]}
    for n, nodes in zip(FIRST, ranked[1:], strict=True):
        roots = tuple((i,) for i in initial[:n])
        if any(r[0] not in initial[:n] for r in nodes):
            raise ValueError("Removed root reappeared")
        # Insert any missing first alternatives, displacing the last
        # descendants. Existing descendants retain their cumulative scores.
        variants[n] = (roots+tuple(r for r in nodes if len(r) > 1))[:max(SIZES)]
    return initial, variants


def measure(grid, truth):
    if not 1 <= len(truth) <= 7:
        raise ValueError("Missing or invalid reference")
    initial, variants = choices(grid)
    result = dict(first_rank=initial.index(truth[0])+1 if truth[0] in initial else 0)
    for width in SIZES:
        raw = variants[0][:width]
        result[f"roots{width}"] = sum(len(p) == 1 for p in raw)
        result[f"tree{width}"] = accepted(raw, truth)
        for k in FIRST:
            result[f"tree{width}_first{k}"] = accepted(variants[k][:width], truth)
    return result
