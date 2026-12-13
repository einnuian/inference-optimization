"""Time complete development answers with a common verifier and frozen inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import device_info, digest, read, resolve, snapshot, source, target_model
from .best import audit
from .controlled import check_widths, tiles, verify
from .diagnostic import read_compact
from .joint import check_adapters, check_projections, order_for, register
from .math_panel import CAP, CAPACITY, grade, tokenize, verified
from .order_check import routed_model_check
from .pilot import append, load_model, run_one
from .rivals import load_rival
from .tree import TreeQwen
from .wide import author

# A chain padded with a tree layout isolates branch attention. Both the
# restricted and best-first selectors receive 15 nodes and the same logits.
GROUPS = [
    ("target", ("serial", "hf")),
    ("dspark", ("graph-7", "graph-11")),
    ("dflash-author", ("graph-15",)),
    ("xpress", ("graph-512", "graph-full")),
    ("dspine", ("graph-15", "graph-tree-chain-shared", "graph-tree-best-shared",
                "graph-tree-double-shared", "graph-tree-packed-shared", "graph-tree-double-segments")),
]
SCRATCH = ("graph-7", "graph-tree-recursive-7-segments", "graph-tree-recursive-15-segments")


def study_groups(suffix_ids=None):
    """Keep the previous complete-answer study available for its original receipts."""
    if suffix_ids is None:
        return GROUPS
    from .narrow import suffix_variants
    return [
        ("target", ("serial", "hf")),
        ("dspark", ("graph-7", "graph-11", "graph-tree-best-d11-w15-flex-shared",
                    *suffix_variants("dspark", suffix_ids))),
        ("dflash-author", ("graph-15",)),
        ("xpress", ("graph-512",)),
        ("dspine", ("graph-15", "graph-tree-best-shared", "graph-tree-best-flex-shared",
                    *suffix_variants("dspine", suffix_ids))),
    ]


def bundle(args, decoder, net, groups=None):
    methods, weights = {}, {}
    for name, policies in study_groups(args.suffix_ids) if groups is None else groups:
        if name == "target":
            register(methods, decoder, name, ["serial"])
            if "hf" in policies:
                register(methods, net, name, ["hf"])
            continue
        if name in ("xpress", "dspine"):
            model, weights[name] = load_rival(args.root, name, net)
        else:
            path, weights[name] = resolve(args.root, name)
            if name == "dflash-author":
                model = author(args.root, path)
            else:
                model = load_model(path, name, disable_mmap=True)
        register(methods, decoder, name, policies, model)
    if args.compact:
        key, model, h = read_compact(args.compact)
        if key != "prefix-2304":
            raise ValueError("Expected the final prefix model")
        register(methods, decoder, "compact", SCRATCH, model.cuda())
        weights["compact"] = h
    return methods, weights


def case_record(item, outcome, result):
    ids = result["ids"]
    return dict(index=item.index, tokens=len(ids), output=digest(ids), outcome=outcome,
                rounds=result["rounds"], accepted=result["accepted"])


def warmup(methods, warm, eos):
    checks = check_adapters(methods, warm)
    projections = check_projections(methods, warm)
    results = {}
    for (key, policy), (model, draft) in methods.items():
        group = []
        for _, prompt in warm:
            rec = run_one(model, draft, policy, prompt, 32, eos, audit=True)
            group.append(digest(rec["ids"]))
        results[key+"/"+policy] = group
    for name, hashes in results.items():
        if name != "target/hf" and hashes != results["target/serial"]:
            raise ValueError(f"Warmup differs from the controlled target: {name}")
    return dict(outputs=results, adapters=checks, projections=projections, warmups=len(warm))


def validate_search():
    from .best_kernel import from_logp
    x = 3*torch.randn((10, 15, 16, 16), device="cuda")
    x[0] = 0
    x[1] = x[1].round()
    logp = x.log_softmax(-1)
    audit(from_logp(logp), logp)
    return len(x)


def qualification(target, decoder, warm, compact, *, wide=False):
    details = dict(matrix=tiles(target), grids=validate_search())
    decoder.uniform_norm = decoder.uniform_silu = True
    decoder.capture([1, 8, 12, 16])
    decoder.capture_tree(shared=True)
    if wide:
        decoder.capture_tree(k=31, shared=True)
    if compact:
        decoder.capture_tree(k=7, shared=True)
    details["widths"] = [verify(target, decoder, ids, top=16) for _, ids in warm]
    check_widths(details["widths"], decoder.graphs)
    # Cross tile boundaries at early and late positions. Include a query
    # after committing a path which leaves non-contiguous rows in storage.
    history = warm[0][1]
    details["routes"] = []
    for n in (63, 64, 511, 2047):
        ids = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        for rows in ([8, 16] if compact else [16]) + ([32] if wide else []):
            checked = routed_model_check(decoder, ids, shared=True, rows=rows)
            details["routes"].append(dict(prefix=n, width=rows, **checked))
    return details


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer
    from ..qualify_released import PROMPTS
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    identity = device_info(args.gpu)
    source(args.root)
    path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    eos = sorted(read(path/"generation_config.json")["eos_token_id"])
    items = verified(args.root, tok, args.study)[:args.count]
    identity.update(inputs=digest([x.ids for x in items]), n=len(items), cap=CAP, eos=eos)
    inputs = [torch.tensor([x.ids], device="cuda") for x in items]
    warm = [(str(i), torch.tensor([tokenize(tok, text)], device="cuda")) for i, text in enumerate(PROMPTS)]
    net = target_model(path, disable_mmap=True)
    decoder = TreeQwen(net, capacity=CAPACITY, fixed=True, ordered=True)
    checks = qualification(net, decoder, warm, args.compact is not None)
    if args.suffix_ids is not None:
        from .narrow import ORDER_SHA, training_ids
        decoder.vocabulary_order = training_ids(args.root)
        identity.update(suffix_ids=args.suffix_ids, vocabulary=ORDER_SHA)
    methods, weights = bundle(args, decoder, net)
    checks.update(warmup(methods, warm, set(eos)))
    write_json(args.out/"checks.json", checks)
    torch.cuda.reset_peak_memory_stats()
    f = args.out/"timing.jsonl"
    with f.open("x") as stream:
        for rep in range(2):
            for index in (range(len(items)) if rep == 0 else reversed(range(len(items)))):
                item = items[index]
                order = order_for(methods, f"math/{index}", rep)
                rows = []
                for pos, (k, p) in enumerate(order):
                    model, draft = methods[k, p]
                    result = run_one(model, draft, p, inputs[index], CAP, set(eos))
                    rows.append((pos, k+"/"+p, result))
                for pos, method, result in rows:
                    outcome = grade(tok, result["ids"], eos, item.gold)
                    append(stream, dict(method=method, batch=1, repeat=rep, order=pos,
                                        seconds=result["seconds"], responses=[case_record(item, outcome, result)]))
                print("ANSWER", rep, index, len(rows), flush=True)
    write_json(args.out/"complete.json", dict(identity=identity, weights=weights,
               methods=[k+"/"+p for k, p in methods], checks=sha_file(args.out/"checks.json"),
               peak=torch.cuda.max_memory_allocated(), sha256=sha_file(f)))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "study"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--compact", type=Path)
    p.add_argument("--suffix-ids", type=int, choices=(8192, 32768))
    p.add_argument("--gpu", choices=("L40", "L40S", "A6000"), required=True)
    p.add_argument("--count", type=int, choices=(4, 8, 16, 32), default=32)
    run(p.parse_args())


if __name__ == "__main__":
    main()
