"""Exercise every restricted projection with real weights on CPU before GPU timing."""

import argparse
import gc
from pathlib import Path

import torch

from .artifacts import resolve, snapshot, source, target_model
from .decode import generate
from .graphdraft import prepare
from .joint import check_adapters, check_projections, history_groups, search_groups, vocabulary_groups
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
    group_args = parser.add_mutually_exclusive_group()
    group_args.add_argument("--search", action="store_true")
    group_args.add_argument("--tree-temperature", action="store_true")
    group_args.add_argument("--history", action="store_true")
    group_args.add_argument("--suffix-ids", type=int, choices=(8192, 32768))
    args = parser.parse_args()
    root = args.root
    source(root)
    torch.manual_seed(42)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    qwen = CPUVerifier(net, capacity=96, fixed=False)
    if args.tree_temperature:
        args.search = True
    if not args.search:
        qwen.vocabulary_order = training_ids(root)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    answer, _ = generate(qwen, prompt, None, 14, set())
    if args.tree_temperature:
        from .temperature import groups as temperature_groups
        groups = temperature_groups()
    elif args.suffix_ids is not None or args.history:
        groups = history_groups(args.suffix_ids)
    else:
        groups = search_groups() if args.search else vocabulary_groups()
    for key, policies in groups:
        if key not in ("dspark", "dspine"):
            continue
        if key == "dspine":
            weights, _ = load_rival(root, key, qwen, "cpu")
        else:
            path, _ = resolve(root, key)
            weights = load_model(path, key, "cpu", disable_mmap=True)
        graphs = prepare(weights, key, policies, qwen, capture=False)
        methods = {(key, p): (qwen, g) for p, g in graphs.items()}
        check = check_adapters if args.search else check_projections
        warm = [("a", prompt.repeat(1, 3)), ("b", prompt)]
        checks = check(methods, warm)
        if args.tree_temperature:
            from .temperature import check_scores
            checks.extend(check_scores(methods, warm))
        print("AUDITS", key, len(checks), flush=True)
        traces = {}
        for p, draft in graphs.items():
            if ("tree-best" if args.search else "vocab-") not in p:
                continue
            if hasattr(draft, "generate_tree"):
                ids, events = draft.generate_tree(qwen, prompt, len(answer), set(), audit=True)
                audit_tree(events, ids, set(), len(answer))
            else:
                ids, events = generate(qwen, prompt, draft, len(answer), set(), audit=True)
                replay(events, ids, set(), len(answer))
            if args.search:
                name = p.replace("-flex-shared", "-shared")
                if traces.setdefault(name, events) != events:
                    raise ValueError("Cache copy strategy changed the committed path")
                result = {"tokens": len(ids)}
            else:
                result = draft.short.audit()
            print("SCORE", key, p, len(events), result, ids == answer, flush=True)
            if ids != answer:
                raise ValueError("Committed prefix differs from greedy Qwen")
        del draft, graphs, methods, weights
        gc.collect()


if __name__ == "__main__":
    main()
