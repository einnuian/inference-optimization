"""Separate changes in arithmetic from path, sibling and KV errors on shared prefixes."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, read, source, target_model
from .graphdraft import prepare
from .native_panel import LIMIT, validate_ids
from .pilot import append, run_one
from .quality_cases import D31, NATIVE, describe, first, intervention, scores, study
from .quality_path import controlled_prefix, transformers_prefix


def begin(args, method):
    data = read(args.out/"cases.json")
    dest = args.out/method
    dest.mkdir(parents=True, exist_ok=False)
    info = device_info(args.gpu)
    info.update(requests=digest(data), method=method)
    print("BEGIN", info, flush=True)
    return data, dest, info


def finish(dest, info):
    write_json(dest/"complete.json", dict(identity=info, sha256=sha_file(dest/"evidence.jsonl")))
    print("COMPLETE", info["method"], flush=True)


def extensions(data, case, generate):
    """Keep prefix, forced token, remaining cap and original stopping rules common."""
    result = {}
    for token in intervention(case):
        supplied = case["history"] + [token]
        answer = generate(data["inputs"][case["index"]] + supplied, data["cap"]-len(supplied))
        validate_ids(answer, data["cap"]-len(supplied), data["eos"])
        result[str(token)] = supplied+answer
    return result


@torch.inference_mode()
def controlled(args):
    from .rivals import load_rival
    from .verified_panel import runtime
    data, dest, info = begin(args, "controlled")
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = target_model(data["paths"]["target"], disable_mmap=True)
    target = runtime(net, LIMIT, "p2")
    weights, revision = load_rival(args.root, "dspine", net)
    if Path(data["paths"]["dspine"]).name != revision:
        raise ValueError("Changed DSpine release")
    draft = prepare(weights, "dspine", (D31,), target)[D31]
    eos = set(data["eos"])
    def tensor(ids):
        return torch.tensor([ids], device="cuda", dtype=torch.long)
    def continuation(model, proposer, ids, cap):
        return run_one(model, proposer, D31, tensor(ids), cap, eos, audit=True)["ids"]
    with (dest/"evidence.jsonl").open("x") as stream:
        for index, case in enumerate(data["cases"]):
            prompt = data["inputs"][case["index"]]
            history = case["history"]
            controlled = controlled_prefix(target, draft, prompt, history)
            reference = transformers_prefix(net, prompt, history)
            generation = {}
            for name, model, proposer in (("serial", target, None), ("tree", target, draft),
                                          ("transformers", net, None)):
                generation[name] = extensions(data, case, lambda ids, cap: continuation(model, proposer, ids, cap))
            append(stream, dict(case=index, controlled=controlled, transformers=reference, forced=generation))
            if index % 10 == 0:
                print("PREFIX", index, flush=True)
        # Reuse the identical BF16 weights, promoted to FP32. This sensitivity
        # control does not change how the deployed systems choose their tokens.
        del target, weights, draft, model, proposer
        gc.collect()
        torch.cuda.empty_cache()
        net.float()
        for index, case in enumerate(data["cases"]):
            ids = tensor(data["inputs"][case["index"]] + case["history"])
            y = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits
            if y.dtype != torch.float32:
                raise ValueError("Expected FP32 output")
            append(stream, dict(case=index, fp32=describe(y[0, -1])))
    finish(dest, info)


def logged(engine, ids, cap, eos):
    params = dict(temperature=0., max_new_tokens=cap, stop_token_ids=eos, ignore_eos=False,
                  no_stop_trim=True, skip_special_tokens=False)
    row = engine.generate(input_ids=list(ids), sampling_params=params, return_logprob=True,
                          top_logprobs_num=5, logprob_start_len=-1)
    out = list(row["output_ids"])
    validate_ids(out, cap, eos)
    meta = row["meta_info"]
    top = meta["output_top_logprobs"]
    if (meta.get("prompt_tokens") != len(ids) or meta.get("cached_tokens", 0)
            or meta.get("completion_tokens") != len(out) or len(top) != len(out)):
        raise ValueError("Changed SGLang input or missing per-token log probabilities")
    return out, top


def native(args):
    from .native_engine import Sglang
    name = args.method
    data, dest, info = begin(args, name)
    runner = Sglang(name.split("/")[1], data["paths"], info)
    traces = {}
    eos = data["eos"]
    def continuation(ids, cap):
        return runner.call(ids, cap, eos)[1]
    try:
        with (dest/"evidence.jsonl").open("x") as stream:
            for index, case in enumerate(data["cases"]):
                i, j = case["index"], case["offset"]
                prompt = data["inputs"][i]
                if i not in traces:
                    plain = continuation(prompt, data["cap"])
                    ids, top = logged(runner.engine, prompt, data["cap"], eos)
                    old = data["original"][str(i)][name]
                    traces[i] = (ids, top, dict(unchanged=ids == plain, reproduced=plain == old,
                                               baseline=digest(plain), logged=digest(ids),
                                               first_difference=None if plain == old else first(plain, old)))
                ids, top, repeat = traces[i]
                reached = len(ids) > j and ids[:j] == case["history"]
                observed = scores(top[j], ids[j]) if reached else None
                y, fresh = logged(runner.engine, prompt+case["history"], 1, eos)
                append(stream, dict(case=index, repeat=repeat, cached=observed, fresh=scores(fresh[0], y[0]),
                                    forced=extensions(data, case, continuation)))
                if index % 10 == 0:
                    print("NATIVE PREFIX", name, index, flush=True)
    finally:
        runner.close()
    finish(dest, info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "engine", "controlled", "score"))
    parser.add_argument("--gpu", choices=GPUS)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--method", choices=NATIVE)
    parser.add_argument("--count", type=int, choices=(24,))
    parser.add_argument("--profile", choices=("dspine-depth",))
    args = parser.parse_args()
    if args.action == "prepare":
        cases = study(args)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/"cases.json", cases)
        print("FROZEN", len(cases["cases"]), digest(cases), flush=True)
    elif args.action == "engine":
        native(args)
    elif args.action == "controlled":
        controlled(args)
    else:
        from .quality_score import score
        score(args)


if __name__ == "__main__":
    main()
