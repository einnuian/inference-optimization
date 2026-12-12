"""Check the exact input, output and branch order of the grouped attention kernel."""
from __future__ import annotations

from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import PANEL_SHA
from .drift import describe, trajectory
from .pilot import append
from .static import ancestry, attention


def sample_paths(start, width, device):
    """A binary tree whose siblings share a rotary position and have different KV."""
    path = []
    for i in range(width):
        path.append([*path[(i-1)//2], i] if i else [0])
    allowed = torch.tensor([[j in p for j in range(width)] for p in path], device=device)
    logical = allowed.long().sum(-1)+start-1
    slots = torch.arange(start, start+width, device=device)
    return allowed, logical, slots


@torch.inference_mode()
def test_attention(device="cuda"):
    from .ordered import chronological
    rows = 16
    cap = 1536
    rng = torch.Generator(device).manual_seed(42)
    reports = []
    for start in [1, 58, 253, 999, cap-rows]:
        def data(h, n):
            return torch.randn(1, h, n, 128, generator=rng, device=device, dtype=torch.bfloat16)
        q, k, v = data(32, rows), data(8, cap), data(8, cap)
        allowed, logical, slots = sample_paths(start, rows, device)
        for tree in [False, True]:
            mask = torch.arange(cap, device=device)[None] < start
            mask = mask.expand(rows, -1).clone()
            mask[:, start:start+rows] = allowed if tree else allowed.new_ones((rows, rows)).tril()
            pos = logical if tree else slots
            route = ancestry(slots, mask) if tree else None
            y = chronological(q, k, v, pos, route)
            ref = attention(q.float(), k.float(), v.float(), mask)
            rel = float((y.float()-ref).norm()/ref.norm())
            exact = []
            for j in range(rows):
                a = k.clone()
                b = v.clone()
                tail = slots[mask[j, start:start+rows]]
                a[:, :, start:start+len(tail)] = k.index_select(2, tail)
                b[:, :, start:start+len(tail)] = v.index_select(2, tail)
                actual = chronological(q[:, :, j:j+1], a, b, pos[j:j+1])
                exact.append(torch.equal(actual, y[:, j:j+1]))
            rec = dict(start=start, tree=tree, loss=rel, exact=sum(exact))
            if not 0 <= rel <= .007 or not all(exact):
                raise ValueError(f"Inconsistent chronological attention: {rec}")
            reports.append(rec)
    return reports


def check_sequences(folder: Path, net, fixed, cases, eos, cap, identity):
    logs = folder/"comparisons.jsonl"
    exact = True
    with logs.open("x") as stream:
        for i, (_, prompt) in enumerate(cases):
            ids, ref = trajectory(net, prompt, cap, eos)
            def run(n):
                return trajectory(fixed, prompt, cap, eos, answer=ids, block=n)[1]
            one = run(1)
            contrasts = {"native_vs_ordered": describe(ref, one)}
            for n in [8, 12, 16]:
                result = describe(one, run(n))
                exact &= result["identical_logits"] == result["steps"] == result["identical_states"]
                contrasts[f"ordered_one_vs_{n}"] = result
            append(stream, dict(prompt=i+1, tokens=len(ids), comparisons=contrasts))
            print("CHECK", i+1, len(ids),
                  {k: (v["identical_logits"], v["different"]) for k, v in contrasts.items()}, flush=True)
    write_json(folder/"study.json", dict(identity=identity, panel=PANEL_SHA, cap=cap,
               prompts=len(cases), file=sha_file(logs), exact=exact,
               positions="zero-based output, prompt predicts position zero"))
    return exact
