"""Compare the state before the last forced query at constant query length."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .cpu_quality import complete

SCHEDULES = ("incremental", "together", "split")
PAIRS = (("incremental", "together"), ("incremental", "split"), ("split", "together"))


def continue_from(step, prompt, supplied, eos, cap, schedule):
    """The split schedule groups all supplied history except its last token."""
    if (schedule not in SCHEDULES or not prompt or not 0 < len(supplied) < cap
            or any(t in eos for t in supplied)):
        raise ValueError("Expected an active prefix and a registered schedule")
    if schedule == "split":
        head = supplied[:-1]
        tail = complete(step, prompt+head, supplied[-1:], eos, cap-len(head), False)
        return head+tail
    return complete(step, prompt, supplied, eos, cap, schedule == "together")


@dataclass(frozen=True)
class Boundary:
    keys: torch.Tensor
    values: torch.Tensor
    last_query: int

    @classmethod
    def capture(cls, cache, length, width):
        """Copy the state once the model consumes the final supplied token.

        Earlier positions in the cache remain unchanged after an append.
        The final position records the contribution of the last query.
        """
        if not 1 <= width <= length or not cache.layers or cache.get_seq_length() != length:
            raise ValueError("Incorrect cache boundary")
        def collect(name):
            tensors = [getattr(layer, name) for layer in cache.layers]
            if any(x.ndim != 4 or x.shape[0] != 1 or x.shape[2] != length for x in tensors):
                raise ValueError("Expected one full-attention history in every layer")
            result = torch.cat(tensors, 0).cpu()
            if not torch.isfinite(result).all():
                raise ValueError("Invalid cached state")
            return result
        k, v = collect("keys"), collect("values")
        if k.shape != v.shape or k.dtype != v.dtype:
            raise ValueError("Inconsistent KV shapes or precision")
        return cls(k, v, width)


def distance(a, b):
    if a.shape != b.shape or a.ndim != 4 or min(a.shape) < 1 or a.dtype != b.dtype:
        raise ValueError("Mismatched state tensors")
    change = (a != b).any(dim=(1, 3))
    where = change.nonzero()
    return dict(layer_positions=len(where), first=None if not len(where) else where[0].tolist(),
                maximum=float((a.float()-b.float()).abs().max()))


def compare(left, right):
    data = {"query_width": [left.last_query, right.last_query]}
    for field in ("keys", "values"):
        x, y = getattr(left, field), getattr(right, field)
        data[field] = dict(prior=distance(x[:, :, :-1], y[:, :, :-1]),
                           last=distance(x[:, :, -1:], y[:, :, -1:]))
    return data


def inspect(states, length):
    if set(states) != set(SCHEDULES):
        raise ValueError("Missing a cache schedule")
    if [states[k].last_query for k in SCHEDULES] != [1, length, 1]:
        raise ValueError("The final query has the wrong width")
    return {a+"/"+b: compare(states[a], states[b]) for a, b in PAIRS}
