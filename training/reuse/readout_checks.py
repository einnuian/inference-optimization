"""Qualify both captured readouts on the same confirmed histories before timing."""
import math

import torch
from torch.nn.functional import linear

from .artifacts import digest
from .best import audit
from .group_graph import same
from .narrow import ORDER_SHA
from .packet_checks import LENGTHS
from .paired_parity import repeat
from .readout_graph import ROWS
from .verify_latency import require_equal
from .vocabulary import top16

VOCAB = 151936


def _shortlist(scores, candidates, ids=None):
    """Count full-head cutoff differences and enforce global tie order on the packed head."""
    if (candidates.shape != (31, 16) or candidates.dtype not in (torch.int32, torch.long)
            or scores.shape != (31, VOCAB if ids is None else ROWS)
            or not torch.isfinite(scores).all()):
        raise ValueError("Expected 31 finite projections with 16 integer candidates each")
    if ids is not None:
        ordered, columns = ids.sort()
        require_equal(candidates, ordered[top16(scores[:, columns])], "packed global top 16")
        return 0
    selected = candidates.long().sort(-1).values
    if (selected.min() < 0 or selected.max() >= VOCAB or (selected.diff() == 0).any()):
        raise ValueError("Expected 16 distinct vocabulary IDs per position")
    actual = scores.gather(-1, selected).sort(-1, descending=True).values
    require_equal(actual, scores.topk(16).values, "full top 16 scores")
    return int((selected != top16(scores)).any(-1).sum())


def _check(draft, tokens, prefill, pos, n):
    if draft.graph is None:
        raise ValueError("Capture both draft graphs before qualification")
    draft.begin(tokens, prefill, pos, n)
    # The four matched histories all fill the complete 32-row context window.
    # Poison every new cache row and output so a skipped replay cannot pass.
    if draft.width != 32 or draft.window != 32 or draft.cursor != n-32:
        raise ValueError("Expected the last 32 confirmed inputs and 32 proposal rows")
    writes = [t[:, :, n-32:n+32] for pair in draft.bank for t in pair]
    for tensor in writes:
        tensor.fill_(float("nan"))
    for key in ("last_hidden", "last_scores", "last_candidates", "output"):
        tensor = getattr(draft, key, None)
        if tensor is not None:
            tensor.fill_(float("nan") if tensor.is_floating_point() else -1)
    block, _ = draft.propose(tokens, n)
    if not torch.isfinite(torch.stack(writes)).all():
        raise ArithmeticError("Draft replay skipped a cache write")
    grid, values = draft.refiner.last_grid
    tree = draft.refiner.tree
    hidden = draft.last_hidden
    if (hidden.shape != (31, draft.head.weight.size(1)) or not torch.isfinite(hidden).all()
            or grid.shape != (1, 31, 16) or values.shape != (1, 31, 16, 16)
            or not torch.isfinite(values).all() or block.ids.shape != (1, 31)
            or tree.parent.shape != (1, 31)):
        raise ValueError("Expected a finite 31-position grid and 31 tree nodes")
    pack = draft.pack
    projected = linear(hidden[None], draft.head.weight)[0] if pack is None else linear(hidden, pack.packed)
    require_equal(draft.last_scores, projected, "captured projection")
    require_equal(grid[0], draft.last_candidates, "grid candidates")
    ties = _shortlist(draft.last_scores, grid[0], None if pack is None else pack.ids)
    audit(tree, values.float().log_softmax(-1))
    require_equal(block.ids, tree.tokens(grid), "tree tokens")
    return (block.ids, tree), ties


@torch.inference_mode()
def qualify(engine, full, reduced, warm, order):
    """Give each pair the same prefill, including the verifier's greedy anchor."""
    if (any(len(items) != 4 for items in (full, reduced, engine.banks, warm))
            or len({id(d) for d in full + reduced}) != 8
            or order.device.type != "cpu" or order.dtype != torch.long or order.ndim != 1
            or digest(order.tolist()) != ORDER_SHA):
        raise ValueError("Expected four owner pairs and the frozen training order")
    head, pack = engine.target.get_output_embeddings(), reduced[0].pack
    if (len(head.weight) != VOCAB or pack is None or pack.weight is not head.weight
            or pack.rule != "fixed" or not pack.ready or any(d.pack is not None for d in full)
            or any(d.pack is not pack for d in reduced) or any(d.head is not head for d in full + reduced)):
        raise ValueError("Expected a shared Qwen head and one fixed training pack")
    ids = order[:ROWS].to(head.weight.device)
    require_equal(pack.ids, ids, "training IDs")
    require_equal(pack.packed, head.weight.index_select(0, ids), "packed rows")
    ordered, columns = ids.sort()
    rows = []
    for i, n in enumerate(LENGTHS):
        bank, a, b = engine.banks[i], full[i], reduced[i]
        tokens, pos = repeat(warm[i], n+1), bank.all_pos[None]
        prefill = bank(tokens[:, :n], pos[:, :n], bank.make_cache(), True, True, logits_to_keep=1)
        tokens[:, n] = prefill.logits[:, -1].argmax(-1)
        original, ties = _check(a, tokens, prefill, pos, n)
        packed, _ = _check(b, tokens, prefill, pos, n)
        require_equal(a.last_hidden, b.last_hidden, "shared hidden states")
        reference = a.last_scores[:, ordered]
        delta = (reference.float()-b.last_scores[:, columns].float()).abs()
        changed = (ordered[top16(reference)] != b.last_candidates).any(-1)
        other = (a.last_candidates.sort(-1).values != b.last_candidates).any(-1)
        reorder = ~other & (a.last_candidates != b.last_candidates).any(-1)
        rows.append(dict(owner=i, prefix=n, full_tie_sets=ties, different=int(delta.count_nonzero()),
                         changed_sets_vs_full=int(other.sum()), reordered_sets=int(reorder.sum()),
                         max_error=float(delta.max()), rounding_changed_sets=int(changed.sum()),
                         same_full_tree=same(original, packed)))
    validate(rows)
    return rows


def validate(rows):
    """Check all four prefixes and the numerical diagnostics after JSON round-trip."""
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("Expected four readout checks")
    counts = ("owner", "prefix", "full_tie_sets", "different", "rounding_changed_sets",
              "changed_sets_vs_full", "reordered_sets")
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or any(type(row.get(k)) is not int for k in counts)
                or (row["owner"], row["prefix"]) != (i, LENGTHS[i])
                or type(row.get("same_full_tree")) is not bool
                or type(row.get("max_error")) is not float
                or not math.isfinite(row["max_error"]) or row["max_error"] < 0
                or (row["max_error"] == 0) != (row["different"] == 0)
                or not 0 <= row["full_tie_sets"] <= 31 or not 0 <= row["different"] <= 31*ROWS
                or not 0 <= row["changed_sets_vs_full"] <= 31
                or not 0 <= row["reordered_sets"] <= 31-row["changed_sets_vs_full"]
                or not 0 <= row["rounding_changed_sets"] <= min(31, row["different"])):
            raise ValueError("Inconsistent readout qualification")
