"""Compare extending a chain and allocating branches under a common verifier width.

Every answer supplies a fixed serial trajectory. We score all starting positions
before walking each policy separately. Only the prefix through the anchor can
influence the draft. Qwen's later tokens enter only the replay measurements.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .decode import decode_head
from .extension import counts, scores, visits
from .fork import progress_on_reference
from .grid import PASS_SHA, label, transfer_rows
from .mtp_tree import propose
from .paired import export
from .pilot import load_model
from .trajectory import TRACE_SHA, references
from .tree_replay import heap_steps

DEPTHS = (7, 11, 15)


def compare(grid, answer, dense, mode):
    n, d, k = grid.candidates.shape
    if (n != len(answer)-1 or d not in DEPTHS or mode not in ("recursive", "parallel")
            or dense.shape != (n, d) or grid.scores.shape != (n, d, k, k)
            or not torch.isfinite(grid.scores).all() or (grid.candidates.diff(dim=-1) <= 0).any()):
        raise ValueError("Invalid candidate table or reference")
    chain = grid.chain()
    same = (chain == dense).all(1)
    if mode == "recursive" and not same.all():
        raise ValueError("A recursive transition changed the dense chain")
    truth = torch.stack([label(candidates, answer[j+1:])
                         for j, candidates in enumerate(grid.candidates)])
    remaining = torch.arange(n, 0, -1)
    linear = counts(chain.tolist(), answer)
    policies = {"chain": linear}
    for nodes in (15, 31):
        for protect in sorted({0, 7, d}):
            tree = grid.tree(nodes, keep=protect)
            reach = progress_on_reference(tree, truth, remaining)
            if protect:
                lower = torch.tensor(linear).clamp_max(protect+1)
                if (reach < lower).any():
                    raise ValueError("A guaranteed chain prefix disappeared")
            policies[f"tree-{nodes}-keep{protect}"] = reach.tolist()
        policies[f"heap-{nodes}"] = heap_steps(grid.scores, truth, nodes, 1.)
    rows = []
    for name, advances in policies.items():
        route = visits(advances)
        rows.append(dict(depth=d, proposal=mode, method=name, starts=n, rounds=len(route),
                         dense_matches=int(same.sum()), improved=sum(a>b for a,b in zip(advances,linear)),
                         worsened=sum(a<b for a,b in zip(advances,linear)),
                         past_core=sum(advances[i] > 8 for i in route)))
    return rows, dict(scores=grid.scores, target=truth, chain=linear)


def study(target, draft, prompt, answer):
    seq = torch.tensor([prompt+answer])
    starts = torch.arange(len(prompt), seq.size(1)-1)
    anchor = seq[0, starts]
    out = target.model(input_ids=seq, output_hidden_states=True, use_cache=False)
    features = torch.cat([out.hidden_states[i+1] for i in draft.target_layer_ids], dim=-1)
    del out
    records, tables = [], {}
    for depth in DEPTHS:
        base = scores(draft, features, seq, starts, depth, "stair")
        dense = decode_head(draft, base, anchor)
        if depth == 7:
            core = dense
        for mode in ("recursive", "parallel"):
            grid = propose(draft.markov_head, base, anchor, mode)
            rows, table = compare(grid, answer, dense, mode)
            tables[depth, mode] = table
            records.extend(dict(core_equal=int((dense[:, :7] == core).all(1).sum()), **r) for r in rows)
        del base
    return records, tables


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--transfer", type=Path)
    args = p.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    incoming = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    cases = list(incoming)
    if len(cases) != (20 if args.transfer else 10):
        raise ValueError("Incomplete development panel")
    target = target_model(path, device="cpu", disable_mmap=True)
    weights, revision = resolve(args.root, "dspark")
    draft = load_model(weights, "dspark", device="cpu", disable_mmap=True)
    records, files = [], {}
    for i, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
        rows, tables = study(target, draft, prompt, answer)
        file = folder/f"scores-{i:02d}.pt"
        torch.save(tables, file)
        files[file.name] = sha_file(file)
        records.extend(dict(prompt=i, **r) for r in rows)
        print("SCORED", i, len(answer)-1, [r["rounds"] for r in rows
              if r["proposal"] == "recursive" and r["method"] in ("chain", "tree-15-keep0")],
              flush=True)
    output = folder/"depth.csv"
    output.write_text(export(records))
    write_json(folder/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspark=revision, panel=PANEL_SHA, reference=PASS_SHA if args.transfer else TRACE_SHA,
               dtype=str(next(draft.parameters()).dtype), tables=files, sha256=sha_file(output)))


if __name__ == "__main__":
    main()
