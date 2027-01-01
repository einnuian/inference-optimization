"""Compare graph replays against the same private histories before timing."""
from types import SimpleNamespace

import torch

from .artifacts import digest
from .order_check import sample_paths
from .packet_checks import LENGTHS, MULTI
from .packet_layout import CAPACITY
from .paired_parity import repeat
from .paired_qwen import PairedQwen

REORDERED = ((3, 0), (2, 0, 3), (3, 1, 0, 2))
GROUPS = tuple((i,) for i in range(4)) + MULTI + REORDERED
WIDTH = 32


def _banks(baseline, grouped):
    if (baseline is grouped or baseline.capacity != grouped.capacity
            or len(baseline.banks) != 4 or len(grouped.banks) != 4
            or any(a is not b for a, b in zip(baseline.banks, grouped.banks, strict=True))):
        raise ValueError("Both verifiers must share the same four private banks")
    storage = [bank.storage for bank in baseline.banks]
    first = storage[0]
    if any(x.shape != first.shape or x.device != first.device or x.dtype != first.dtype
           or x.size(-2) != baseline.capacity or not x.is_contiguous()
           or not x.numel() or not x.is_floating_point() for x in storage):
        raise ValueError("Expected matching contiguous KV banks")
    starts = sorted(x.data_ptr() for x in storage)
    if any(b-a < first.nbytes for a, b in zip(starts, starts[1:])):
        raise ValueError("Private banks overlap")
    return storage


def _same(a, b, label):
    # Integer views distinguish signed zeros and preserve arbitrary untouched NaN payloads.
    if (a.dtype != b.dtype or a.shape != b.shape or a.device != b.device
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))):
        raise ArithmeticError(f"Replay changed {label}")


def _outputs(results, blocks, layers):
    for result, block in zip(results, blocks, strict=True):
        if len(result.hidden_states) != layers+1:
            raise ValueError("Expected the embedding and every layer output")
        values = (result.logits, *result.hidden_states)
        if any(x.ndim != 3 or x.shape[:2] != block.tokens.shape or not x.size(2) for x in values):
            raise ValueError("Expected one logit and hidden vector per tree row")
        yield values


@torch.inference_mode()
def checked_verify(baseline, grouped, blocks):
    """Return the candidate outputs and leave its KV writes ready for compaction."""
    storage = _banks(baseline, grouped)
    PairedQwen.key(blocks, 4, 128)
    writes = {}
    for block in blocks:
        start = int(block.slots[0])
        end = start + WIDTH
        if (block.key[1:] != (WIDTH, True) or start < 1 or end > baseline.capacity
                or block.slots.dtype != torch.long
                or not torch.equal(block.slots, torch.arange(start, end, device=block.slots.device))):
            raise ValueError("Expected 32 consecutive private slots for each tree")
        writes[block.owner] = slice(start, end)

    # One snapshot suffices. Replace only the permitted slots with the baseline writes.
    expected = [x.clone() for x in storage]
    for i, rows in writes.items():
        storage[i][..., rows, :].fill_(float("nan"))
    reference = baseline.verify(blocks)
    for i, rows in writes.items():
        written = storage[i][..., rows, :]
        if not torch.isfinite(written).all():
            raise ArithmeticError(f"Invalid or missing baseline KV write for owner {i}")
        expected[i][..., rows, :].copy_(written)
    for i, bank in enumerate(storage):
        _same(expected[i], bank, f"baseline KV outside the submitted slots for owner {i}")

    # A singleton replay reuses the baseline graph's output buffers.
    layers = storage[0].size(0)
    saved = [tuple(x.clone() for x in values) for values in _outputs(reference, blocks, layers)]
    for i, rows in writes.items():
        storage[i][..., rows, :].fill_(float("nan"))
    actual = tuple(grouped.verify(blocks))
    for i, bank in enumerate(_banks(baseline, grouped)):
        if bank is not storage[i]:
            raise ValueError("A replay replaced private storage")
        _same(expected[i], bank, f"candidate KV for owner {i}")
    for block, left, right in zip(blocks, saved, _outputs(actual, blocks, layers), strict=True):
        if not torch.stack([torch.isfinite(x).all() for x in left]).all():
            raise ArithmeticError(f"Nonfinite verifier output for owner {block.owner}")
        _same(left[0].argmax(-1), right[0].argmax(-1), f"greedy decisions for owner {block.owner}")
        for j, (a, b) in enumerate(zip(left, right, strict=True)):
            label = f"hidden state {j-1}" if j else "logits"
            _same(a, b, f"{label} for owner {block.owner}")
    return actual


def _scope(group, replay):
    return dict(owners=list(group), prefixes=[LENGTHS[i] for i in group], width=WIDTH,
                trees=[("binary", "chain")[(i+replay) % 2] for i in group], replay=replay,
                identical_decisions=WIDTH*len(group), identical_logits=True, identical_states=True,
                identical_cache=True, untouched_preserved=True, finite_writes=True)


def validate(records):
    """Recheck coverage and strict JSON field types on CPU."""
    expected = [_scope(group, replay) for group in GROUPS for replay in range(2)]
    if records != expected or digest(records) != digest(expected):
        raise ValueError("Expected exact private replay checks for every owner order and tree")


def _tree(kind, start, device):
    if kind == "binary":
        path, logical, _ = sample_paths(start, WIDTH, device)
        return SimpleNamespace(depth=(logical[1:]-start)[None], visible=path[None, 1:, 1:])
    depth = torch.arange(1, WIDTH, device=device)[None]
    return SimpleNamespace(depth=depth, visible=depth[:, None] <= depth[:, :, None])


@torch.inference_mode()
def challenges(baseline, grouped, warm):
    """Replay each graph twice with distinct tokens and a changed path for every owner."""
    _banks(baseline, grouped)
    if baseline.capacity != CAPACITY or len(warm) != 4:
        raise ValueError("Use four private prompts at the registered capacity")
    for bank, prompt, n in zip(baseline.banks, warm, LENGTHS, strict=True):
        bank(repeat(prompt, n), bank.all_pos[None, :n], bank.make_cache(), True, True,
             logits_to_keep=1)
    records = []
    for group in GROUPS:
        for replay in range(2):
            row = _scope(group, replay)
            blocks = []
            for i, kind in zip(group, row["trees"], strict=True):
                device = warm[i].device
                ids = torch.arange(WIDTH, device=device)[None] + WIDTH*(2*i+replay)
                blocks.append(baseline.block(i, ids, LENGTHS[i], _tree(kind, LENGTHS[i], device)))
            checked_verify(baseline, grouped, blocks)
            records.append(row)
    validate(records)
    return records
