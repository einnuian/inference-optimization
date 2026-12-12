"""Limit the drafter's vocabulary projection while Qwen keeps every output row."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .artifacts import digest
from .mtp_tree import Grid, factors
from .vocabulary import CONTEXT, WINDOW, frequency_order

ORDER_SHA = "46a04ab3210990008aed492ef2fc6bc4dda73c98218fda8c62bf84434dfa5b08"


# Each row of the discarded suffix contributes at most one token identifier.
# Compare two sources with and without alternative tokens from accepted rows.
SINGLE_IDS = ("proposal", "prediction", "verified-proposal", "verified-prediction")
ID_STUDY = ("context", "verified", "rejected", *SINGLE_IDS)


def training_ids(root):
    order = frequency_order(root)
    if len(order) != 67214 or digest(order.tolist()) != ORDER_SHA:
        raise ValueError("Training-only vocabulary changed")
    return order


def winner(scores, ids):
    """Choose the lowest global ID on ties, including across the two projections."""
    high = scores.amax(-1, keepdim=True)
    return torch.where(scores == high, ids, torch.iinfo(ids.dtype).max).amin(-1)


def ranked_columns(scores, ids):
    """Pick 16 columns by score, resolving a cutoff tie by global token ID.

    The packed vocabulary always has at least 16 distinct finite candidates.
    Invalid duplicates are masked to negative infinity before selection.
    All strictly higher scores fit. Only the remaining places need ordering
    by ID. Both selections have fixed output sizes for the CUDA graph.
    """
    if (scores.ndim < 1 or scores.size(-1) < 16 or ids.shape != scores.shape[-1:]
            or ids.device != scores.device or ids.dtype not in (torch.int32, torch.long)):
        raise ValueError("Each score column needs one token identifier")
    cutoff = scores.topk(16, dim=-1, sorted=False).values.amin(-1, keepdim=True)
    rank = torch.where(scores == cutoff, ids.int(), torch.iinfo(torch.int32).max)
    rank = torch.where(scores > cutoff, -1, rank)
    return rank.topk(16, dim=-1, largest=False, sorted=False).indices


def retained_rows(scores, ids):
    """Qwen columns are in vocabulary order. Replay stores the set in ID order."""
    return ranked_columns(scores, ids).sort(-1).values


class Readout:
    """A prepacked training vocabulary and bounded per-request token IDs."""

    def __init__(self, head, order, k, mode, transition=None):
        if (
            mode not in ("fixed", "context", "verified", "longer", "rejected", *SINGLE_IDS)
            or not 16 <= k <= len(order)
            or order.device.type != "cpu"
            or order.ndim != 1
            or order.dtype != torch.long
            or order.min() < 0
            or order.max() >= len(head)
            or len(order.unique()) != len(order)
            or head.ndim != 2
            or head.requires_grad
        ):
            raise ValueError("Require a frozen readout and distinct in-range frequency IDs")
        self.mode = mode
        core = order[:k].sort().values
        self.pad = int(core[0])
        self.core = core.to(head.device)
        self.head, self.packed = head, head.index_select(0, self.core).contiguous()
        self.transition = transition
        self.bytes = self.packed.numel() * head.element_size()
        if transition is not None:
            if (
                transition.markov_head_type != "vanilla"
                or transition.markov_w2.bias is not None
                or len(transition.markov_w2.weight) != len(head)
            ):
                raise ValueError("Require DSpark's first-order correction")
            self.shift = transition.markov_w2.weight.index_select(0, self.core).contiguous()
            self.bytes += self.shift.numel() * self.shift.element_size()
        simple = mode in ("fixed", "context", "proposal", "prediction")
        self.history = 0 if simple else WINDOW + 16 * (mode == "longer")
        self.columns = torch.arange(len(head), dtype=torch.int32, device=head.device) if self.history else None
        self.boundary = CONTEXT + 16 * self.history
        extra = 0 if mode == "fixed" else self.boundary + 16 * 16 * (mode == "rejected")
        if mode in SINGLE_IDS:
            extra += 16
        self.extra = self.core.new_full((extra,), self.pad)
        self.offset = torch.arange(extra, device=head.device)
        self.first = self.core.new_full((len(head),), extra)
        self.first.index_fill_(0, self.core, -1)
        self.last_ids = self.last_valid = None

    def reset(self, logits):
        """Only the final, already computed prefill row enters the request."""
        if self.mode != "fixed":
            self.extra.fill_(self.pad)
        if self.history:
            self.accept(logits[0, -1:])

    def accept(self, rows, discarded=None):
        """Use only the preceding verification. Never copy discarded K/V or features."""
        if not self.history:
            return
        if rows.ndim != 2 or not 1 <= len(rows) <= WINDOW or rows.size(1) != len(self.head):
            raise ValueError("Expected one row for each committed input")
        if self.mode == "rejected":
            fork = self.extra[self.boundary:].view(16, 16)
            if discarded is not None and (
                discarded.ndim != 2 or len(rows) + len(discarded) > 16
                or discarded.size(1) != len(self.head)
            ):
                raise ValueError("Expected the unused suffix of one verification")
            fork.fill_(self.pad)
            if discarded is not None and len(discarded):
                fork[:len(discarded)].copy_(retained_rows(discarded, self.columns))
        right = self.extra[CONTEXT:self.boundary].view(self.history, 16)
        selected = retained_rows(rows, self.columns)
        if len(rows) < self.history:
            right[: -len(rows)].copy_(right[len(rows) :].clone())
        right[-len(rows) :].copy_(selected)

    def save_discarded(self, proposal, prediction):
        """Copy one identifier per discarded input from the original GPU tensors."""
        if (self.mode not in SINGLE_IDS or proposal.shape != prediction.shape
                or proposal.ndim != 1 or len(proposal) > 15
                or proposal.dtype != self.core.dtype or prediction.dtype != self.core.dtype
                or proposal.device != self.core.device or prediction.device != self.core.device):
            raise ValueError("Expected paired token IDs for a single discarded suffix")
        ids = proposal if self.mode.endswith("proposal") else prediction
        buffer = self.extra[self.boundary:]
        buffer[:len(ids)].copy_(ids)
        buffer[len(ids):].fill_(self.pad)

    def prefix(self, tokens, start):
        if not 0 <= start < tokens.size(1) or tokens.size(0) != 1:
            raise ValueError("Missing committed anchor")
        if self.mode != "fixed":
            n = min(start + 1, CONTEXT)
            self.extra[:n].copy_(tokens[0, start + 1 - n : start + 1])

    def project(self, hidden):
        """Perform separate matrix products to avoid copying the static rows per round."""
        base = F.linear(hidden, self.packed)
        correction = self.shift if self.transition is not None else None
        ids = self.core
        if self.mode != "fixed":
            # Only the first occurrence of a new token is eligible. Representing
            # padding by an existing core ID also keeps CUDA graph sizes fixed.
            table = self.first.clone()
            table.scatter_reduce_(0, self.extra, self.offset, reduce="amin", include_self=True)
            valid = table.index_select(0, self.extra) == self.offset
            fresh = F.linear(hidden, self.head.index_select(0, self.extra))
            base = torch.cat([base, fresh.masked_fill(~valid, -torch.inf)], -1)
            ids = torch.cat([ids, self.extra])
            if correction is not None:
                delta = self.transition.markov_w2.weight.index_select(0, self.extra)
                correction = torch.cat([correction, delta])
            self.last_valid = valid
        self.last_ids = ids
        return base, ids, correction

    def dspark(self, hidden, anchor, refiner=None):
        """Apply conditional corrections only to the selected readout rows."""
        base, ids, weight = self.project(hidden)
        head = self.transition
        prev = anchor
        chosen, hints, sources = [], [], []
        for raw in base.unbind(1):
            sources.append(prev)
            z = raw + F.linear(head.markov_w1(prev), weight)
            prev = winner(z, ids)
            chosen.append(prev)
            if refiner is not None:
                hints.append(z)
        if refiner is None:
            return torch.stack(chosen, 1)
        hint = torch.stack(hints, 1)
        local = ranked_columns(hint, ids)
        cand, permutation = ids[local].sort(-1)
        local = local.gather(-1, permutation)
        source = torch.stack(sources, 1)
        prev = torch.cat([anchor[:, None, None].expand(-1, 1, 16), cand[:, :-1]], 1)
        codes, w = factors(head, prev)
        values = base.gather(-1, local).unsqueeze(2) + codes @ w[cand].transpose(-1, -2)
        values = torch.where(
            (prev == source[:, :, None]).unsqueeze(-1), hint.gather(-1, local).unsqueeze(2), values
        )
        refiner.grid = Grid(cand, values.float())
        refiner.tree = refiner.grid.tree(refiner.rows)
        return refiner.tree.tokens(cand)

    def dspine(self, hidden, stash, ids, refiner):
        values, vocabulary, _ = self.project(hidden)
        local = ranked_columns(values, vocabulary)
        candidates = vocabulary[local].sort(-1).values
        return refiner.select_candidates(candidates, stash, ids)

    def audit(self, *, prefill=None):
        """Check the actual device selection against the CPU replay before timing."""
        if prefill is not None and self.history:
            from .vocabulary import top16

            observed = self.extra[self.boundary-16:self.boundary].cpu()
            expected = top16(prefill[0, -1].cpu())
            if not torch.equal(observed, expected):
                raise ValueError("Live prefill alternatives differ from replay")
        valid = (
            self.core if self.mode == "fixed" else torch.cat([self.core, self.extra[self.last_valid]])
        )
        if self.last_ids is None or not torch.equal(valid.unique(), self.last_ids.unique()):
            raise ValueError("Vocabulary changed during capture")
        if len(valid.unique()) != len(valid):
            raise ValueError("Duplicate candidate or invalid projection")
        return dict(rows=len(valid), capacity=len(self.last_ids), packed_bytes=self.bytes,
                    cutoff_tie="lowest-token-id",
                    checked_prefill=bool(prefill is not None and self.history))


# Map the selected projection to its otherwise identical full-vocabulary control.
def variants(key):
    if key not in ("dspark", "dspine"):
        return {}
    control = "graph-11" if key == "dspark" else "graph-15"
    tree = "graph-tree-d11-w15-segments" if key == "dspark" else "graph-tree-double-segments"
    out = {}
    for cap in (2048, 8192):
        for mode in ("fixed", "context", "verified"):
            name = f"graph-vocab-{mode}-{cap}"
            out[name] = (control, cap, mode)
            if cap == 8192:
                out[f"graph-tree-vocab-{mode}-{cap}-segments"] = (tree, cap, mode)
    return out


def history_variants(key):
    """Hold capacity fixed across the last-48 and last-32 plus fork comparisons."""
    if key not in ("dspark", "dspine"):
        return {}
    control = "graph-11" if key == "dspark" else "graph-15"
    return {
        f"graph-vocab-{mode}-{cap}": (control, cap, mode)
        for cap in (8192, 32768)
        for mode in ("fixed", "verified", "longer", "rejected")
    }


def suffix_variants(key, cap):
    if cap not in (8192, 32768):
        raise ValueError("Use an existing frequency list")
    if key not in ("dspark", "dspine"):
        return {}
    control = "graph-11" if key == "dspark" else "graph-15"
    return {f"graph-vocab-{mode}-{cap}": (control, cap, mode) for mode in ID_STUDY}


def projection(key, policy):
    return (variants(key) | history_variants(key)
            | suffix_variants(key, 8192) | suffix_variants(key, 32768))[policy]
