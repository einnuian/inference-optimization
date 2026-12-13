"""Check two concurrent greedy requests on real Qwen weights before timing GPUs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import digest, read, snapshot, source, target_model
from .graphdraft import GraphDraft
from .paired_decode import MAX_MATCHES, POLICIES, generate
from .paired_qwen import PairedQwen
from .peers import catalog
from .pilot import append
from .rivals import load_rival
from .transfer_probe import MATH_INPUTS, MATH_RECORDS, math_inputs

PAIR_CAP = 512


def summarize(pair, calls, cap, eos, policy, joint):
    """Check ownership, final correction, active widths and exact call counts."""
    if len(pair) != 2 or policy not in POLICIES:
        raise ValueError("Expected two complete request records")
    lengths = [len(steps) for _, steps in pair]
    simultaneous = min(lengths)
    if calls != (max(lengths) if joint else sum(lengths)):
        raise ValueError("Mismatched joint or separate calls")
    for ids, steps in pair:
        if (not 1 <= len(ids) <= cap or any(t in eos for t in ids[:-1])
                or len(ids) < cap and ids[-1] not in eos or 1+sum(s[2] for s in steps) != len(ids)):
            raise ValueError("Incomplete or overlong generated answer")
        for j, (width, hits, n, reused, *_) in enumerate(steps):
            expect = {"serial": 0, "chain": 15}.get(policy, 31)
            if policy == "expand" and j >= simultaneous:
                expect = 63
            if (width != expect or reused or not 0 <= hits <= min(n, MAX_MATCHES[policy])
                    or n < 1 or n-hits not in (0, 1) or j+1 < len(steps) and hits == n):
                raise ValueError("Wrong row ownership or invalid correction")
    return dict(calls=calls, lengths=lengths, overlap=simultaneous,
                tokens=[len(ids) for ids, _ in pair],
                finished=[ids[-1] in eos for ids, _ in pair],
                outputs=[digest(ids) for ids, _ in pair],
                paths=[digest([step[:4] for step in steps]) for _, steps in pair])


def ordinary(net, prompt, cap, eos):
    stops = sorted(eos)
    result = net.generate(prompt, do_sample=False, max_new_tokens=cap, use_cache=True,
                          eos_token_id=stops, pad_token_id=stops[0], attention_mask=torch.ones_like(prompt))
    n = prompt.size(1)
    if not torch.equal(result[:, :n], prompt):
        raise ValueError("Ordinary generation changed its prompt")
    return result[0, n:].tolist()


def compare(a, b):
    return [x == y for x, y in zip(a, b, strict=True)]


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use sixteen CPU threads for this comparison")
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    torch.manual_seed(42)
    path = snapshot(args.root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    prompts, _ = math_inputs(args.math)
    inputs = [torch.tensor([x]) for x in prompts[:2]]
    cap = args.cap
    target = target_model(path, device="cpu", disable_mmap=True)
    weights, revision = load_rival(args.root, "dspine", target, "cpu")
    if revision != catalog()["models"]["dspine"]["revision"]:
        raise ValueError("Unexpected released drafter")
    engine = PairedQwen(target, fixed=False)
    version = dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET, dspine=revision,
                   prompts=digest(prompts[:2]), panel=MATH_INPUTS, answers=MATH_RECORDS,
                   cap=cap, torch=str(torch.__version__), threads=torch.get_num_threads())
    write_json(args.out/"inputs.json", version)
    baseline = [ordinary(target, p, cap, eos) for p in inputs]
    public = [digest(ids) for ids in baseline]
    print("ORDINARY", [len(x) for x in baseline], flush=True)
    data = args.out/"records.jsonl"
    with data.open("x") as stream:
        append(stream, dict(policy="transformers", ids=baseline))
        controls = {}
        for policy, name in POLICIES.items():
            drafts = [GraphDraft(weights, "dspine", name, target)
                      if name is not None else None for _ in range(2)]
            for joint in (False, True):
                pair, calls = generate(engine, inputs, drafts, policy, cap, eos, joint=joint, audit=True)
                stats = summarize(pair, calls, cap, eos, policy, joint)
                if policy == "serial" and not joint:
                    serial = stats["outputs"]
                if not joint:
                    controls[policy] = stats
                check = dict(ordinary=compare(stats["outputs"], public),
                             serial=compare(stats["outputs"], serial),
                             same_outputs=compare(stats["outputs"], controls[policy]["outputs"]),
                             same_paths=compare(stats["paths"], controls[policy]["paths"]))
                append(stream, dict(policy=policy, joint=joint, ids=[p[0] for p in pair],
                                    checks=check, stats=stats))
                print("PAIR", policy, joint, stats["lengths"], calls, check, flush=True)
    write_json(args.out/"complete.json", dict(inputs=sha_file(args.out/"inputs.json"),
               records=sha_file(data), methods=list(POLICIES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "math", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--cap", choices=(32, PAIR_CAP), type=int, required=True)
    run(parser.parse_args())
