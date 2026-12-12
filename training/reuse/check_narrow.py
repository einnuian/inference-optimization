"""Exercise every restricted projection with real weights on CPU before GPU timing."""

import argparse
import gc
from pathlib import Path

import torch

from .artifacts import resolve, snapshot, source, target_model
from .decode import generate
from .graphdraft import prepare
from .joint import check_projections, vocabulary_groups
from .narrow import training_ids
from .pilot import load_model, replay
from .rivals import load_rival
from .tree import TreeQwen, audit_tree


class CPUVerifier(TreeQwen):
    def verify_tree(self, ids, tree, cache, *, shared=False):
        # CPU uses the full masked reference. GPU logic tests the shared-history
        # CUDA kernel against serial Qwen before the measured requests.
        return super().verify_tree(ids, tree, cache, shared=False)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(42)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    qwen = CPUVerifier(net, capacity=96, fixed=False)
    qwen.vocabulary_order = training_ids(root)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    answer, _ = generate(qwen, prompt, None, 14, set())
    for key, policies in vocabulary_groups():
        if key not in ("dspark", "dspine"):
            continue
        if key == "dspine":
            weights, _ = load_rival(root, key, qwen, "cpu")
        else:
            path, _ = resolve(root, key)
            weights = load_model(path, key, "cpu", disable_mmap=True)
        graphs = prepare(weights, key, policies, qwen, capture=False)
        methods = {(key, p): (qwen, g) for p, g in graphs.items()}
        checks = check_projections(methods, [("a", prompt.repeat(1, 3)), ("b", prompt)])
        print("AUDITS", key, len(checks), flush=True)
        for p, draft in graphs.items():
            if "vocab-" not in p:
                continue
            if hasattr(draft, "generate_tree"):
                ids, events = draft.generate_tree(qwen, prompt, len(answer), set(), audit=True)
                audit_tree(events, ids, set(), len(answer))
            else:
                ids, events = generate(qwen, prompt, draft, len(answer), set(), audit=True)
                replay(events, ids, set(), len(answer))
            result = draft.short.audit()
            print("SCORE", key, p, len(events), result, ids == answer, flush=True)
            if ids != answer:
                raise ValueError("Committed prefix differs from greedy Qwen")
        del draft, graphs, methods, weights
        gc.collect()


if __name__ == "__main__":
    main()
