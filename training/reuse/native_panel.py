"""Pair unmodified serving engines, ordinary Qwen and changes to each drafter.

The request file contains token IDs and checkpoint identities. The scorer opens
the answer key after generation. Each process writes private, replayable evidence.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import device_info, digest, panel, read, resolve, snapshot, source, target_model
from .peers import resolve_peer

CACHE_PROFILES = ("cache", "dspine-cache")
DEPTH_PROFILES = ("depth", "dspine-depth")
ROUTE_PROFILES = ("adaptive", "dspine-adaptive")
FORECAST_PROFILES = ("forecast", "dspine-forecast")
WIDTH_PROFILES = ("width", "dspine-width")
RETRIEVAL_PROFILES = ("retrieval-256", "retrieval-2304", "retrieval-width-42", "retrieval-width-43",
                      "retrieval-width-44")
PROFILES = ("dspine", "dspark", "joint", "serving", "compact", "fold", "scores", *CACHE_PROFILES, *DEPTH_PROFILES,
            *ROUTE_PROFILES, *WIDTH_PROFILES, *FORECAST_PROFILES, *RETRIEVAL_PROFILES)
TARGET = ("serial", "hf")
DSPINE = ("graph-15", "graph-tree-best-flex-shared", "graph-tree-best31-flex-shared",
          "graph-tree-best31-t20-flex-shared")
DSPARK = ("graph-7", "graph-11-first7", "graph-11", "graph-open-11", "graph-15",
          "graph-tree-best-d7-w31-flex-shared", "graph-tree-best-d11-w15-flex-shared",
          "graph-tree-best-d11-w31-flex-shared", "graph-tree-best-d11-w31-t20-flex-shared")
MIXED = 30
MATH_COUNTS = (4, 8, 16, 24, 32)
LIMIT = 2304
PLUGIN = "07f326a047f1d6c2f2a10451d80799499dad1406"


def groups(profile):
    if profile not in PROFILES:
        raise ValueError(profile)
    if profile == "serving":
        return [("target", ()), ("dspark", ()), ("dflash-author", ())]
    if profile in WIDTH_PROFILES:
        from .width_benchmark import ARMS
        return [("target", ("serial",)), ("dspine", ARMS)]
    if profile in ROUTE_PROFILES+FORECAST_PROFILES:
        from .route_benchmark import FIXED
        return [("target", ("serial",)), ("dspine", FIXED)]
    if profile in DEPTH_PROFILES:
        from .depth_benchmark import ARMS
        return [("target", ("serial",)), ("dspine", ARMS)]
    if profile in CACHE_PROFILES:
        from .verify_requests import POLICIES
        return [("target", ("serial",)), ("dspine", POLICIES[1:])]
    tables = [("target", TARGET)]
    if profile in ("dspark", "joint"):
        tables.append(("dspark", DSPARK))
    if profile in ("dspine", "joint"):
        tables.append(("dspine", DSPINE))
    if profile == "joint":
        tables += [("dflash-author", ("graph-15",)), ("xpress", ("graph-512",))]
    return tables


def controlled_methods(profile):
    if profile == "serving":
        return []
    names = [(k, p) for k, arms in groups(profile) for p in arms]
    if profile in FORECAST_PROFILES:
        from .forecast_checks import POLICIES
        return names + [("dspine", p) for p in POLICIES] + [("transformers", "generate")]
    if profile in ROUTE_PROFILES:
        from .adaptive_depth import POLICY
        return names + [("dspine", POLICY), ("transformers", "generate")]
    if profile in DEPTH_PROFILES:
        return names
    if profile in CACHE_PROFILES:
        return names + [(k+"-cache", p) for k, p in names]
    if profile == "compact":
        from .history_benchmark import METHODS
        names.extend(("compact", p) for p in METHODS)
    if profile == "scores":
        from .score_benchmark import methods as score_methods
        names.extend(score_methods())
    if profile == "fold":
        from .fold_benchmark import methods as projection_methods
        names.extend(projection_methods())
    if profile in RETRIEVAL_PROFILES:
        from .retrieval_benchmark import methods
        names.extend(methods(profile))
    names.append(("transformers", "generate"))
    if profile in ("joint", "dspark"):
        names.append(("deepspec", "dspark"))
    return names


def engines(profile):
    """Each modified drafter has a native implementation and an undrafted control."""
    if profile not in PROFILES:
        raise ValueError(profile)
    result = []
    if profile in ("joint", "dspine", "dspine-cache", "dspine-depth", "dspine-adaptive", "dspine-width",
                   "dspine-forecast"):
        result += ["sglang/target", "sglang/dspine"]
    if profile in ("joint", "dspark", "serving"):
        result += ["vllm/target", "vllm/dspark", "vllm/dspark-open-11"]
    if profile in ("joint", "serving"):
        result += ["vllm/dflash-author"]
    return result


def schedule(profile):
    """Place the interleaved controlled methods between opposite native orders."""
    native = engines(profile)
    middle = [("controlled", None)] if controlled_methods(profile) else []
    return [(m, 0) for m in native]+middle+[(m, 1) for m in reversed(native)]


def question_block(items, count):
    """Keep the first eight development questions out of the 24-question follow-up."""
    if count not in MATH_COUNTS or [v.index for v in items] != list(range(32)):
        raise ValueError("Expected the original ordered panel and a registered subset")
    return items[8:] if count == 24 else items[:count]


def requests(root, study, count, profile, *, mirrored=False):
    from transformers import AutoTokenizer
    from ..qualify_released import PROMPTS
    from .math_panel import CAP, tokenize, verified
    path = snapshot(root)
    eos = sorted(read(path/"generation_config.json")["eos_token_id"])
    if count == MIXED:
        warm, cases = panel(path, count, 128, device="cpu")
        rows = [(k, x[0].tolist()) for k, x in cases]
        warm_ids = [x[0].tolist() for _, x in warm]
        workload, cap, receipt = "mixed", 128, None
    elif count in MATH_COUNTS and study:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        rows = [(str(item.index), item.ids) for item in question_block(verified(root, tok, study), count)]
        warm_ids = [tokenize(tok, text) for text in PROMPTS]
        workload, cap, receipt = "gsm8k", CAP, sha_file(study/"panel.json")
    else:
        raise ValueError("Expected the mixed panel or a frozen GSM8K comparison")
    width = 64 if profile in WIDTH_PROFILES else 32
    if (len(rows) != count or len(warm_ids) != 2 or len(set(k for k, _ in rows)) != count
            or any(not ids or len(ids)+cap+width > LIMIT for _, ids in rows)):
        raise ValueError("Invalid panel length, duplicate ID or missing tree capacity")
    checkpoints = {"target": str(path)}
    for key, _ in groups(profile)[1:]:
        draft = resolve_peer(root, key)[0] if key in ("dspine", "xpress") else resolve(root, key)[0]
        checkpoints[key] = str(draft)
    result = dict(profile=profile, workload=workload, cap=cap, count=count, eos=eos,
                  labels=[k for k, _ in rows], inputs=[ids for _, ids in rows], warm=warm_ids,
                  paths=checkpoints, overlap=receipt)
    if profile == "cache" and mirrored:
        raise ValueError("Use dspine-cache to compare the two SGLang process orders")
    if profile == "depth" and mirrored:
        raise ValueError("Use dspine-depth to compare the two SGLang process orders")
    if profile == "width" and mirrored:
        raise ValueError("Use dspine-width for the mirrored SGLang comparison")
    if profile == "forecast" and mirrored:
        raise ValueError("Use dspine-forecast for both SGLang orders")
    if profile == "adaptive" and mirrored:
        raise ValueError("Use dspine-adaptive to compare both SGLang process orders")
    if profile in ("compact", "fold"):
        from .history_benchmark import CHECKPOINT, MODEL_PATH
        if mirrored or sha_file(root/"research-reuse-dec12"/MODEL_PATH) != CHECKPOINT:
            raise ValueError("Use the pinned Compact weights and interleaved request order")
        result["compact"] = CHECKPOINT
    if profile == "scores":
        from .score_benchmark import registered
        if mirrored:
            raise ValueError("Interleave score readouts directly")
        result.update(registered(root))
    if profile in RETRIEVAL_PROFILES:
        from .retrieval_benchmark import registered
        if mirrored:
            raise ValueError("The paired training benchmark interleaves all methods directly")
        result["students"] = registered(root, profile)
    if mirrored:
        result["mirrored"] = True
    return result


def validate_ids(ids, cap, eos):
    if (not isinstance(ids, list) or not 1 <= len(ids) <= cap
            or any(type(t) is not int or not 0 <= t < 151936 for t in ids)
            or any(t in eos for t in ids[:-1]) or (len(ids) < cap and ids[-1] not in eos)):
        raise ValueError("Invalid token IDs or stop location")


def make_record(method, rep, idx, order, elapsed, ids, data, **counters):
    validate_ids(ids, data["cap"], data["eos"])
    if not 0 < elapsed < math.inf:
        raise ValueError("Invalid elapsed time")
    return dict(method=method, repeat=rep, index=idx, order=order, seconds=elapsed,
                input_digest=digest(data["inputs"][idx]), ids=ids, **counters)


def begin(args, method):
    data = read(args.out/"requests.json")
    dest = args.out/method
    phase = args.phase
    if data.get("mirrored"):
        if (method, phase) not in schedule(data["profile"]):
            raise ValueError("Process outside the frozen engine order")
        if phase is not None:
            dest = dest/f"phase-{phase}"
    elif phase is not None:
        raise ValueError("The original schedule uses both repeats in one process")
    dest.mkdir(parents=True, exist_ok=False)
    info = device_info(args.gpu)
    info.update(requests=digest(data), method=method)
    if data.get("mirrored"):
        info.update(phase=phase, begin_ns=time.monotonic_ns())
    print("BEGIN", info, flush=True)
    return data, dest, info


def finish(dest, info, checks):
    if "begin_ns" in info:
        info["end_ns"] = time.monotonic_ns()
    write_json(dest/"checks.json", checks)
    write_json(dest/"complete.json", dict(identity=info, checks=sha_file(dest/"checks.json"),
                                         sha256=sha_file(dest/"timing.jsonl")))
    print("COMPLETE", info["method"], flush=True)


def official(net, draft, policy, prompt, cap, eos):
    """Use the authors' complete single-example path with the loaded, unmodified weights."""
    n = prompt.size(1)
    if policy == "dspark":
        draft.args.max_new_tokens = cap
    torch.cuda.synchronize()
    start = time.perf_counter()
    if policy == "generate":
        out = net.generate(prompt, do_sample=False, max_new_tokens=cap, eos_token_id=eos,
                           use_cache=True, pad_token_id=eos[0], attention_mask=torch.ones_like(prompt))
    else:
        sample = draft.generate_one_sample(input_ids=prompt, stop_token_ids=eos)
        out = sample.output_ids
    ids = out[0, n:].tolist()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if not torch.equal(out[:, :n], prompt):
        raise ValueError("Ordinary generation changed the prompt")
    result = dict(ids=ids, seconds=elapsed, rounds=len(ids)-1, accepted=0)
    if policy == "dspark":
        result.update(deepspec_usage(sample, len(ids), cap))
    return result


def deepspec_usage(sample, length, cap):
    """DeepSpec can finish the final block before slicing the answer at the cap."""
    proposals = sample.proposal_lengths
    accepted = sample.accepted_draft_lengths
    emitted = sample.acceptance_lengths
    n = sample.verify_count
    if (sample.num_output_tokens != length or not 1 <= length <= cap
            or not n == len(proposals) == len(accepted) == len(emitted)
            or length > 1 and not n):
        raise ValueError("Missing DeepSpec proposals")
    for i, (width, hits, count) in enumerate(zip(proposals, accepted, emitted)):
        if (any(type(v) is not int for v in (width, hits, count)) or not 1 <= width <= 7
                or not 0 <= hits <= width or count != hits+1
                and not (i == n-1 and count == hits == width)):
            raise ValueError("Invalid DeepSpec block")
    if (min(cap, 1+sum(emitted)) != length or n and 1+sum(emitted[:-1]) > cap):
        raise ValueError("Invalid DeepSpec termination")
    return dict(rounds=n, accepted=sum(accepted), proposed=sum(proposals))


def author_dspark(net, model):
    from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
    evaluator = Qwen3DSparkEvaluator.__new__(Qwen3DSparkEvaluator)
    evaluator.target_model, evaluator.draft_model = net, model
    evaluator.args = SimpleNamespace(temperature=0., confidence_threshold=0.)
    evaluator.confidence_head_recorder = None
    if evaluator.max_proposal_tokens != 7 or evaluator.EVAL_ATTN_IMPLEMENTATION != "sdpa":
        raise ValueError("Changed DeepSpec evaluator")
    return evaluator


@torch.inference_mode()
def truncation_checks(methods, warm):
    """Compare the truncated graph to the exact first seven IDs of the longer graph."""
    if ("dspark", "graph-11-first7") not in methods:
        return []
    model, short = methods["dspark", "graph-11-first7"]
    other, full = methods["dspark", "graph-11"]
    if other is not model or short.model is not full.model or (short.width, full.width) != (11, 11):
        raise ValueError("Different backbones in the depth control")
    checks = []
    for tag, prompt in warm:
        n = prompt.size(1)
        pos = model.all_pos[None]
        y = model(prompt, pos[:, :n], model.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, y.logits[:, -1].argmax(-1, keepdim=True)], 1)
        for draft in (short, full):
            draft.begin(tokens, y, pos, n)
        x = short.propose(tokens, n)[0].ids
        z = full.propose(tokens, n)[0].ids
        if x.shape != (1, 7) or z.shape != (1, 11) or not torch.equal(x, z[:, :7]):
            raise ValueError("Truncation changed the verified prefix")
        checks.append(dict(prompt=tag, first_seven=digest(x[0].tolist())))
    return checks


@torch.inference_mode()
def controlled(args):
    from .complete_math import bundle, qualification, warmup
    from .joint import order_for
    from .order_check import test_attention
    from .pilot import append, run_one
    from .temperature import check_scores
    from .tree import TreeQwen

    data, dest, info = begin(args, "controlled")
    profile, eos = data["profile"], data["eos"]
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    def tensors(rows):
        return [torch.tensor([ids], device="cuda") for ids in rows]
    warm = list(zip(("0", "1"), tensors(data["warm"])))
    cases = tensors(data["inputs"])
    net = target_model(Path(data["paths"]["target"]), disable_mmap=True)
    decoder = TreeQwen(net, capacity=LIMIT, fixed=True, ordered=True)
    checks = qualification(net, decoder, warm, False, wide=True)
    checks["attention32"] = test_attention(shared=True, rows=32)
    args.compact = None
    methods, revisions = bundle(args, decoder, net, groups=groups(profile))
    if any(revisions[k] != Path(data["paths"][k]).name for k in revisions):
        raise ValueError("Controlled and native models use different weights")
    info["weights"] = revisions
    if profile in DEPTH_PROFILES:
        from .depth_benchmark import bind
        bind(methods, checks, net, warm)
    if profile in WIDTH_PROFILES:
        from .width_benchmark import bind
        bind(methods, checks, net, warm)
    if profile in FORECAST_PROFILES:
        from .forecast_benchmark import bind, evidence
        bind(args.root, methods, checks, net, warm)
    if profile in ROUTE_PROFILES:
        from .route_benchmark import bind, evidence
        bind(methods, checks, net, warm)
    if profile == "compact":
        from . import history_benchmark as history
        methods.update(history.methods_for(history.load(args.root).cuda(), decoder, net, capture=True))
        info["weights"]["compact"] = history.CHECKPOINT
        checks["history"] = history.checks(methods, warm)
    if profile == "fold":
        from .fold_benchmark import prepare as fold_methods
        from .history_benchmark import CHECKPOINT, load as original
        group, checks["folding"] = fold_methods(original(args.root).cuda(), decoder, net, warm, capture=True)
        methods.update(group)
        info["weights"]["compact"] = CHECKPOINT
    if profile == "scores":
        from . import score_benchmark
        group, checks["scores"] = score_benchmark.bind(args.root, data, decoder, net, warm)
        methods.update(group)
        info["weights"].update(data["students"])
    if profile in RETRIEVAL_PROFILES:
        from . import retrieval_benchmark
        group, checks["retrieval"] = retrieval_benchmark.bind(args.root, data, decoder, net, warm)
        methods.update(group)
        info["weights"].update(data["students"])
    checks["truncation"] = truncation_checks(methods, warm)
    checks["temperature"] = check_scores(methods, warm, paired_subset=True)
    checks.update(warmup({k: v for k, v in methods.items() if k[1] != "native"}, warm, set(eos)))
    for (key, policy), (full, eager) in methods.items():
        if policy == "native":
            checks["outputs"][key+"/native"] = [
                digest(run_one(full, eager, "fresh", x, 32, set(eos), audit=True)["ids"])
                for _, x in warm]
    if profile in CACHE_PROFILES:
        from .cache_cost import attach
        attach(methods, checks, net, warm, set(eos))
    elif profile not in DEPTH_PROFILES:
        methods["transformers", "generate"] = net, None
    if ("dspark", "graph-7") in methods:
        model = methods["dspark", "graph-7"][1].model
        methods["deepspec", "dspark"] = net, author_dspark(net, model)
    if list(methods) != controlled_methods(profile):
        raise ValueError("Unexpected benchmark arms")
    for (key, p), (target, draft) in methods.items():
        if key in ("transformers", "deepspec"):
            outputs = []
            for _, prompt in warm:
                ids = official(target, draft, p, prompt, 32, eos)["ids"]
                validate_ids(ids, 32, eos)
                outputs.append(digest(ids))
            checks["outputs"][key+"/"+p] = outputs
    torch.cuda.reset_peak_memory_stats()
    with (dest/"timing.jsonl").open("x") as out:
        for rep in range(2):
            order = range(len(cases)) if not rep else reversed(range(len(cases)))
            for i in order:
                for pos, (k, p) in enumerate(order_for(methods, data["labels"][i], rep)):
                    target, draft = methods[k, p]
                    if k in ("transformers", "deepspec"):
                        result = official(target, draft, p, cases[i], data["cap"], eos)
                    else:
                        result = run_one(target, draft, p, cases[i], data["cap"], set(eos))
                    counts = {key: result[key] for key in ("rounds", "accepted", "proposed")
                              if key in result}
                    if (profile in CACHE_PROFILES+DEPTH_PROFILES+ROUTE_PROFILES+WIDTH_PROFILES
                            +FORECAST_PROFILES+RETRIEVAL_PROFILES+("fold", "scores")
                            and k != "transformers"):
                        counts["trace"] = digest(result["events"])
                    if profile in WIDTH_PROFILES and k == "dspine":
                        counts["verification"] = result["events"]
                    if profile in ROUTE_PROFILES+FORECAST_PROFILES and k == "dspine":
                        counts.update(evidence(p, draft, result["events"]))
                    append(out, make_record(k+"/"+p, rep, i, pos, result["seconds"], result["ids"],
                                           data, **counts))
                print("PAIRED", rep, i, flush=True)
    info["peak"] = torch.cuda.max_memory_allocated()
    finish(dest, info, checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "controlled", "cpu-check", "engine", "score"))
    parser.add_argument("--gpu", choices=("A6000", "L40", "L40S"))
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--count", type=int, choices=(*MATH_COUNTS, MIXED))
    parser.add_argument("--study", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=engines("joint"))
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--phase", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "prepare":
        data = requests(args.root, args.study, args.count, args.profile, mirrored=args.mirrored)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/"requests.json", data)
        if args.mirrored:
            with (args.out/"schedule.tsv").open("x") as stream:
                for method, phase in schedule(args.profile):
                    print(method, "-" if phase is None else phase, sep="\t", file=stream)
        print("FROZEN", args.count, data["workload"], digest(data))
    elif args.action == "engine":
        from .native_engine import measure
        measure(args)
    elif args.action == "controlled":
        controlled(args)
    elif args.action == "cpu-check":
        from .native_qualification import qualify
        qualify(args)
    else:
        from .native_score import score
        score(args)


if __name__ == "__main__":
    main()
