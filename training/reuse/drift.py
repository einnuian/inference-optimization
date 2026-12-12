"""Locate backend disagreements on identical token histories, without a drafter.

Factorial experiment: the dynamic Transformers path or a static KV bank with
grouped attention, crossed with ordinary or row-invariant matrix products.
Read every path on the teacher's exact tokens, including after disagreement.
No token IDs or prompt text are written to disk.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import PANEL_SHA, device_info, panel, read, snapshot, target_model
from .pilot import append
from .static import StaticQwen


@contextmanager
def substitute_linear(net, product):
    """Temporarily replace only bias-free linear products in an eager model."""
    changed = []
    try:
        for layer in net.modules():
            if isinstance(layer, torch.nn.Linear):
                if layer.bias is not None:
                    raise ValueError("Expected bias-free Qwen projections")
                changed.append((layer, "forward" in vars(layer), vars(layer).get("forward")))
                layer.forward = lambda x, current=layer: product(x, current)
        if not changed:
            raise ValueError("No linear modules found")
        yield len(changed)
    finally:
        for layer, had, previous in reversed(changed):
            if had:
                layer.forward = previous
            else:
                del layer.forward


def describe(reference, candidate):
    """Report changes in the greedy winner, margins and layer outputs."""
    original, x = reference
    actual, y = candidate
    if (actual.shape != original.shape or x.shape != y.shape or x.shape[0] != len(actual)
            or actual.ndim != 2 or x.ndim != 3 or actual.shape[1] < 2 or not len(actual)
            or not torch.isfinite(actual).all() or not torch.isfinite(y).all()
            or not torch.isfinite(original).all() or not torch.isfinite(x).all()):
        raise ValueError("Invalid trace")
    def gap(scores):
        top = scores.topk(2).values.float()
        return top[:, 0]-top[:, 1]
    correct, other = original.argmax(1), actual.argmax(1)
    delta = (actual.float()-original.float()).abs()
    value = (x != y).any(-1)
    layers = torch.where(value.any(1), value.long().argmax(1), -1)
    a, b = gap(original), gap(actual)
    changed = []
    for i in (correct != other).nonzero().flatten().tolist():
        drift = (x[i].float()-y[i].float()).norm(dim=-1)/x[i].float().norm(dim=-1).clamp_min(1e-10)
        changed.append(dict(position=i+1, first_layer=int(layers[i]),
                            reference_margin=float(a[i]), alternate_margin=float(b[i]),
                            reference_loss=float(original[i, correct[i]]-original[i, other[i]]),
                            alternate_loss=float(actual[i, other[i]]-actual[i, correct[i]]),
                            relative_l2=drift.tolist(), max_logit_gap=float(delta[i].max())))
    return dict(steps=len(original), different=len(changed), identical_logits=int((delta == 0).all(-1).sum()),
                identical_states=int((layers < 0).sum()), max_logit_gap=float(delta.max()),
                median_reference_margin=float(a.median()), changes=changed)


def trajectory(model, prompt, cap, eos, *, answer=None, block=1, product=None):
    """Consume the prompt once. The common prefill always uses the native model."""
    from transformers import DynamicCache
    if block < 1 or cap < 2 or (answer is None and block != 1):
        raise ValueError("Invalid trajectory")
    cache = getattr(model, "make_cache", DynamicCache)()
    n = prompt.size(1)
    pos = torch.arange(n+cap+block, device=prompt.device)[None]
    first = model(input_ids=prompt, position_ids=pos[:, :n], past_key_values=cache,
                  use_cache=True, output_hidden_states=False, logits_to_keep=1)
    token = int(first.logits[0, -1].argmax())
    if token in eos or (answer is not None and (len(answer) < 2 or token != answer[0])):
        raise ValueError("Prompt mismatch or no decode step")
    del first
    fresh = answer is None
    tokens = [token] if fresh else answer
    remaining = cap-1 if fresh else len(answer)-1
    logits, states = [], []
    swapped = substitute_linear(model, product) if product is not None else nullcontext()
    with swapped as projections:
        if product is not None and projections != 7*len(model.model.layers)+1:
            raise ValueError("Unexpected projection count")
        for i in range(0, remaining, block):
            take = min(block, remaining-i)
            row = prompt.new_tensor([tokens[i:i+take]+[0]*(block-take)])
            p = n+i
            out = model(input_ids=row, position_ids=pos[:, p:p+block],
                        past_key_values=cache, use_cache=True, output_hidden_states=True)
            # All graph buffers get reused on replay. Keep owned copies.
            logits.append(out.logits[0, :take].clone())
            states.append(torch.stack([h[0, :take] for h in out.hidden_states], dim=1))
            if fresh:
                tok = int(logits[-1][0].argmax())
                tokens.append(tok)
                if tok in eos:
                    break
    if len(tokens) != sum(t.size(0) for t in logits)+1:
        raise ValueError("Trace lost a token")
    return tokens, (torch.cat(logits), torch.cat(states))


@torch.inference_mode()
def main():
    from .matmul import linear
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["A6000", "L40S", "L40"], required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = device_info(args.gpu)
    path = snapshot(args.root)
    _, cases = panel(path, 10, 128)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    net = target_model(path, disable_mmap=True)
    fixed, native = StaticQwen(net, fixed=True), StaticQwen(net, fixed=False)
    fixed.capture((1, 8, 16))
    native.capture([1])
    logs = args.out/"comparisons.jsonl"
    with logs.open("x") as stream:
        for i, (_, prompt) in enumerate(cases):
            ids, ref = trajectory(net, prompt, 128, eos)
            def run(backend, **kw):
                return trajectory(backend, prompt, 128, eos, answer=ids, **kw)[1]
            standard = run(native)
            dynamic_fixed = run(net, product=linear)
            one = run(fixed)
            contrasts = {
                "native_vs_static": describe(ref, standard),
                "native_vs_fixed_dynamic": describe(ref, dynamic_fixed),
                "native_vs_fixed_static": describe(ref, one),
                "static_vs_fixed_static": describe(standard, one),
                "fixed_dynamic_vs_fixed_static": describe(dynamic_fixed, one),
                "fixed_one_vs_eight": describe(one, run(fixed, block=8)),
                "fixed_one_vs_sixteen": describe(one, run(fixed, block=16)),
            }
            append(stream, dict(prompt=i+1, tokens=len(ids), comparisons=contrasts))
            print(i+1, len(ids), {k: (v["identical_logits"], v["different"]) for k, v in contrasts.items()},
                  flush=True)
            del standard, dynamic_fixed, one, ref
    write_json(args.out/"study.json", dict(identity=meta, panel=PANEL_SHA, cap=128, prompts=len(cases),
               file=sha_file(logs), positions="zero-based output, prompt predicts position zero"))


if __name__ == "__main__":
    main()
