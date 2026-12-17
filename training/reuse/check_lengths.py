"""Check released weights, causal cache and confidence selection on one toy prefix."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .artifacts import PANEL, read, resolve, snapshot, source, target_model
from .decode import generate
from .peagle import TAPS, forward, load_peagle, pack
from .pilot import load_model, make, replay
from .wide import LENGTHS


def peagle_check(net, model, prompt):
    from transformers import DynamicCache
    # Withhold the final three tokens, then feed their real features after a
    # seven-row draft. The cropped cache should agree with full recomputation.
    tokens = torch.cat([prompt, prompt[:, -1:]], 1)
    n = prompt.size(1)
    pos = torch.arange(n+16)[None]
    y = net.model(input_ids=prompt, output_hidden_states=True, use_cache=False)
    x = torch.cat([y.hidden_states[i] for i in TAPS], -1)
    def compute(cur, start, cache, width=7):
        inputs = pack(tokens, x[:, cur:start], model.mask_hidden, cur, start, pos, width)
        return forward(model, inputs, cache, width)
    cache = DynamicCache()
    compute(0, n-3, cache)
    cache.crop(n-3)
    cached = compute(n-3, n, cache)
    plain = compute(0, n, DynamicCache())
    long = compute(0, n, DynamicCache(), 15)[:, :7]
    for name, candidate in [("cropped", cached), ("extended", long)]:
        relative = float(torch.linalg.norm((candidate-plain).float())/torch.linalg.norm(plain.float()))
        top = int((candidate.argmax(-1) == plain.argmax(-1)).sum())
        print("P-EAGLE", name, "relative L2", relative, "same top", top, "/ 7")
        if not torch.isfinite(candidate).all() or relative > .05:
            raise ValueError("Causal P-EAGLE prefix check failed")


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(42)
    path = snapshot(root)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
    maximum = max(len(tokenizer.apply_chat_template(r["messages"], tokenize=True,
                      return_dict=False, add_generation_prompt=True, enable_thinking=False))
                  for r in read(PANEL)["rows"])
    print("Longest input", maximum, "longest verification position", maximum+256+15)
    net = target_model(path, device="cpu", disable_mmap=True)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    gold, _ = generate(net, prompt, None, 6, set())
    net.latency = [1+.025*i for i in range(16)]  # synthetic curve for exercising the control
    for key, policies in (("peagle", ("fresh", "causal-15")),
                          ("dflash-deepspec", ("fresh", "open-15-full", "stair-15-full")),
                          ("dspark", LENGTHS)):
        ckpt, rev = resolve(root, key)
        if key == "peagle":
            model = load_peagle(ckpt, "cpu")
            peagle_check(net, model, prompt)
        else:
            model = load_model(ckpt, key, device="cpu", disable_mmap=True)
        for policy in policies:
            draft = make(model, key, policy, net)
            ids, events = generate(net, prompt, draft, 6, set(), audit=True)
            replay(events, ids, set(), 6)
            print(key, policy, rev, "same", ids == gold, "widths", [e[0] for e in events], flush=True)
            if ids != gold:
                raise ValueError("Investigate toy mismatch")
            del draft
        del model


if __name__ == "__main__":
    main()
