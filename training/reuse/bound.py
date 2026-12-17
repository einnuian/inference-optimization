"""Measure how much conditional scoring can be skipped on recorded histories.

Use the dense first-order head to simulate bounds that could be tabulated
per predecessor. The bound concerns one fixed score matrix, including ties.
Measure all positions on the actual greedy chain, then report visited rounds
separately. No timings are inferred from these counts.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, read, resolve, snapshot, source, target_model
from .compact import CompactDraft
from .decode import decode_head
from .diagnostic import read_compact
from .extension import counts, scores, visits
from .grid import PASS_SHA, transfer_rows
from .paired import export
from .pilot import load_model
from .trajectory import TRACE_SHA, references

GROUPS = (32, 128, 512)
LIMITS = (1, 4, 16, 64)
DEPTHS = (16, 64, 256, 1024)


def validate(base, shift):
    if (base.ndim != 2 or not base.is_floating_point() or shift.shape != base.shape
            or min(base.shape) < 1 or shift.dtype != base.dtype):
        raise ValueError("Require a pair of equally shaped floating-point score matrices")
    full = base + shift
    if not torch.isfinite(full).all():
        raise ValueError("Scores must be finite")
    return full


def select(score, index):
    """Break score ties by the first token in vocabulary order."""
    z = score.gather(1, index)
    v = z.amax(1, keepdim=True)
    token = torch.where(z == v, index, score.size(1)).amin(1)
    return token, v


def blocks(x, width):
    n, v = x.shape
    if width <= 0 or width > v:
        raise ValueError("Invalid group size")
    if v % width:
        x = torch.nn.functional.pad(x, (0, (-v) % width), value=-torch.inf)
    return x.view(n, -1, width)


def group_counts(base, shift, full, warm, width):
    """Every group with upper limit below any realized score can be dropped."""
    a, b, z = [blocks(x, width) for x in (base, shift, full)]
    upper = a.amax(-1) + b.amax(-1)
    actual = z.amax(-1)
    floor = full.gather(1, warm).amax(1, keepdim=True)
    best = full.amax(1, keepdim=True)
    if ((actual > upper).any() or
            not torch.equal(actual.masked_fill(upper < floor, -torch.inf).argmax(1), actual.argmax(1))):
        raise ValueError("Lost the first winning group")
    # The first count is the smallest prefix of groups in descending upper
    # score that can prove strict dominance. It uses the dense maximum.
    # The second is accessible after evaluating only the warm shortlist.
    return (upper >= best).sum(1), (upper >= floor).sum(1)


def lists(base, shift, full, candidates, corrections, k):
    """Check the union of two sorted prefixes. Ties force a dense fallback."""
    if not 1 <= k < min(candidates.size(1), corrections.size(1)):
        raise ValueError("Require an extra entry for the omitted score bound")
    a, b = candidates[:, :k], corrections[:, :k]
    upper = base.gather(1, candidates[:, k:k+1]) + shift.gather(1, corrections[:, k:k+1])
    primary, _ = select(full, a)
    both, score = select(full, torch.cat((a, b), 1))
    certified = (score > upper).squeeze(1)
    top = full.argmax(1)
    if ((both != top) & certified).any():
        raise ValueError("Invalid shortlist certificate")
    return primary == top, both == top, certified


def audit(base, shift, groups=GROUPS, ks=DEPTHS, limits=LIMITS):
    """A real implementation must include the cost of all lookups and fallbacks."""
    full = validate(base, shift)
    if min(ks) <= 0 or max(ks) >= full.size(1) or min(limits) < 1:
        raise ValueError("Invalid shortlist")
    a = base.topk(max(ks)+1, dim=1).indices
    b = shift.topk(max(ks)+1, dim=1).indices
    values = {}
    for k in ks:
        one, two, ok = lists(base, shift, full, a, b, k)
        values["base", k] = (one, None, None, None)
        values["dual", k] = (two, ok, None, None)
    for width in groups:
        lo, hi = group_counts(base, shift, full, a[:, :min(ks)], width)
        for max_groups in limits:
            # Inspect the groups with the largest upper scores first. If
            # the best remaining bound ties the winner, fall back to dense.
            ok = lo <= max_groups
            values[f"block{width}", max_groups] = (None, ok, lo, hi)
    return full.argmax(1), values


def summarize(data, indexes, slots):
    def onpath(key):
        if data[0][key] is None:
            return None
        return torch.stack([item[key] for item in data], dim=1)[indexes]
    correct, ok, minimum, seeded = (onpath(k) for k in range(4))
    if len(data) != slots or len(indexes) == 0:
        raise ValueError("Missing slots or positions")
    return dict(blocks=len(indexes), decisions=slots*len(indexes),
                same="" if correct is None else int(correct.sum()),
                same_block="" if correct is None else int(correct.all(1).sum()),
                certified="" if ok is None else int(ok.sum()),
                certified_block="" if ok is None else int(ok.all(1).sum()),
                required_groups="" if minimum is None else int(minimum.sum()),
                seeded_groups="" if seeded is None else int(seeded.sum()))


def compare(model, base, anchors, truth):
    if base.size(0) != len(truth)-1 or len(anchors) != len(truth)-1:
        raise ValueError("Mismatched reference")
    reference = decode_head(model, base, anchors)
    route = visits(counts(reference.tolist(), truth))
    prev, parts = anchors, []
    for j, raw in enumerate(base.unbind(1)):
        bias = model.markov_head.compute_step_bias(prev, None)
        prev, record = audit(raw, bias)
        if not torch.equal(prev, reference[:, j]):
            raise ValueError("Conditional score arithmetic changed")
        parts.append(record)
    for sub, index in [("all", list(range(len(reference)))), ("visited", route)]:
        for (kind, k) in parts[0]:
            yield dict(scope=sub, method=kind, limit=k,
                       **summarize([p[kind, k] for p in parts], index, base.size(1)))


def measure(target, dspark, compact, prompt, answer):
    seq = torch.tensor([prompt+answer])
    starts = torch.arange(len(prompt), seq.size(1)-1)
    previous = seq[0, starts]
    out = target.model(input_ids=seq, output_hidden_states=True, use_cache=False)
    features = torch.cat([out.hidden_states[i+1] for i in dspark.target_layer_ids], dim=-1)
    memory = compact.model.memory([out.hidden_states[i+1][0] for i in compact.model.c.taps])
    del out
    for key in ("dspark", "compact"):
        if key == "dspark":
            base = scores(dspark, features, seq, starts, 7, "open")
        else:
            base = compact.head(compact.model(memory, starts, compact.embed(previous)))
        for result in compare(dspark if key == "dspark" else compact, base, previous, answer):
            yield dict(model=key, **result)
        del base


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for arg in ("root", "compact", "replay", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--transfer", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    net = target_model(path, device="cpu", disable_mmap=True)
    ck, rev = resolve(args.root, "dspark")
    draft = load_model(ck, "dspark", device="cpu", disable_mmap=True)
    name, model, h = read_compact(args.compact)
    previous = read(args.replay/"complete.json")["revisions"]
    if name != "prefix-2304" or previous[name] != h:
        raise ValueError("Unexpected compact weights")
    compact = CompactDraft(model, net, "fresh")
    cases = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    records = []
    for i, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
        for row in measure(net, draft, compact, prompt, answer):
            records.append(dict(prompt=i, **row))
        print("Checked", i, len(answer)-1, flush=True)
    if len(records) != (20 if args.transfer else 10)*4*(2*len(DEPTHS)+len(GROUPS)*len(LIMITS)):
        raise ValueError("Missing measurements")
    file = args.out/"bounds.csv"
    file.write_text(export(records))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               source=PASS_SHA if args.transfer else TRACE_SHA, panel=PANEL_SHA, compact=h, dspark=rev,
               dtype=str(next(model.parameters()).dtype), sha256=sha_file(file)))


if __name__ == "__main__":
    main()
