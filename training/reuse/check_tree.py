"""Compare complete greedy paths through the real Qwen3 model on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .artifacts import snapshot, source, target_model
from .decode import generate
from .rivals import load_rival
from .tree import TreeDraft, TreeQwen, audit_tree


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(42)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    qwen = TreeQwen(net, capacity=80, fixed=False)
    parts, rev = load_rival(root, "dspine", net, "cpu")
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    answer, _ = generate(qwen, prompt, None, 15, set())
    print("Reference", rev, len(answer))
    for mode in ("tree-chain", "tree-unit", "tree-half", "tree-double"):
        draft = TreeDraft(parts, mode, qwen)
        ids, events = draft.generate_tree(qwen, prompt, 15, set(), audit=True)
        audit_tree(events, ids, set(), 15)
        print(mode, "matched", ids == answer, "steps", [e[2] for e in events], flush=True)
        if ids != answer:
            raise ValueError("Check routed attention or floating-point order")


if __name__ == "__main__":
    main()
