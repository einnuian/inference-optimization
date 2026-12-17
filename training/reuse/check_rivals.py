"""Check the 16-row adapters with real weights and a toy greedy continuation."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from .artifacts import snapshot, source, target_model
from .decode import generate
from .pilot import replay
from .rivals import RivalDraft, load_rival


def check_cache(net, draft, prompt):
    from transformers import DynamicCache
    n = prompt.size(1)
    positions = torch.arange(n+16, device=prompt.device)[None]
    y = net.model(input_ids=prompt, output_hidden_states=True, use_cache=False)
    ctx = torch.cat([y.hidden_states[i+1] for i in draft.model.target_layer_ids], -1)
    tokens = torch.cat([prompt, prompt[:, -1:]], dim=1)
    cache = DynamicCache()
    draft.predict(tokens, n-3, ctx[:, :-3], cache, positions)
    if cache.get_seq_length() != n-3:
        raise ValueError("Draft rows remained in the committed cache")
    ids, h = draft.predict(tokens, n, ctx[:, -3:], cache, positions)
    fresh, ref = draft.predict(tokens, n, ctx, DynamicCache(), positions)
    error = float((h-ref).float().norm()/ref.float().norm())
    print(draft.key, "cached relative L2", error, "same predictions", int((ids == fresh).sum()), "/ 15")
    if (cache.get_seq_length() != n or not torch.isfinite(h).all() or not torch.isfinite(ref).all()
            or error > .05 or not (0 <= ids).all() or not (ids < 151936).all()):
        raise ValueError("Cropped cache failed recomputation check")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(42)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    gold, _ = generate(net, prompt, None, 12, set())
    for key, policies in (("dspine", ("fresh",)), ("xpress", ("fresh", "full"))):
        parts, rev = load_rival(root, key, net, "cpu")
        for policy in policies:
            draft = RivalDraft(parts, key, policy, net)
            check_cache(net, draft, prompt)
            ids, events = generate(net, prompt, draft, 12, set(), audit=True)
            replay(events, ids, set(), 12)
            print(key, policy, rev, "same as serial", ids == gold, "accepted", [e[1] for e in events])
            if ids != gold:
                raise ValueError("Investigate serial mismatch on the toy prefix")
            del draft
        del parts
        gc.collect()


if __name__ == "__main__":
    main()
