"""Exercise the static drafter with real frozen weights on a small CPU example."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from .artifacts import resolve, snapshot, source, target_model
from .decode import generate
from .graphdraft import GraphDraft, GraphTree
from .pilot import load_model, make
from .rivals import load_rival
from .tree import TreeQwen, audit_tree
from .wide import author

MODES = {
    "dspark": {"graph-7": "fresh", "graph-11": "stair-11-full",
               "graph-open": "open-15-full", "graph-15": "stair-15-full"},
    "dflash-deepspec": {"graph-7": "fresh", "graph-15": "stair-15-full"},
    "dflash-author": {"graph-15": "fresh"},
    "xpress": {"graph-512": "fresh", "graph-full": "full"},
    "dspine": {"graph-15": "fresh", "graph-tree-unit": "tree-unit",
               "graph-tree-double": "tree-double"}}


@torch.inference_mode()
def test_one(key, parts, qwen, prompt, answer, tokens, y):
    for p, reference in MODES[key].items():
        tree = p.startswith("graph-tree")
        cls = GraphTree if tree else GraphDraft
        draft = cls(parts, key, p, qwen, capacity=96)
        ref = make(parts, key, reference, qwen)
        pos = torch.arange(96)[None]
        # Reuse one bank for a long prompt, a single correction, a full round
        # and a shorter new prompt. Future answer tokens never enter the input.
        totals = []
        full = draft.width + int(key in ("dspark", "dflash-deepspec"))
        for start, increment in [(19, 0), (20, 1), (20+full, full), (5, 0)]:
            for d in (draft, ref):
                if increment:
                    d.slices.append(torch.cat([y.hidden_states[j+1][:, start-increment:start]
                                               for j in d.model.target_layer_ids], dim=-1))
                else:
                    d.begin(tokens[:, :start+1], y, pos, start)
            actual, _ = draft.propose(tokens[:, :start+1], start)
            expected, _ = ref.propose(tokens[:, :start+1], start)
            if actual.ids.shape != expected.ids.shape:
                raise AssertionError("Different draft sizes")
            totals.append([int((actual.ids == expected.ids).sum()), actual.ids.numel()])
        if tree:
            ids, events = draft.generate_tree(qwen, prompt, len(answer), set(), audit=True)
            audit_tree(events, ids, set(), len(answer))
        else:
            ids, events = generate(qwen, prompt, draft, len(answer), set(), audit=True)
        print(key, p, totals, "verified", ids == answer, "progress", [e[2] for e in events], flush=True)
        if ids != answer:
            raise AssertionError("Committed prefix differs from greedy Qwen")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(42)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    qwen = TreeQwen(net, capacity=96, fixed=False)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    answer, _ = generate(qwen, prompt, None, 14, set())
    seq = prompt.repeat(1, 6)
    y = net(seq, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    for key in MODES:
        if key in {"dspine", "xpress"}:
            parts, _ = load_rival(root, key, qwen, "cpu")
        else:
            path, _ = resolve(root, key)
            parts = (author(root, path, "cpu") if key == "dflash-author"
                     else load_model(path, key, "cpu", disable_mmap=True))
        test_one(key, parts, qwen, prompt, answer, seq, y)
        del parts
        gc.collect()


if __name__ == "__main__":
    main()
