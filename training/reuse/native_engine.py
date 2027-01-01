"""Measure one native engine in a fresh process on the assigned development GPU."""
from __future__ import annotations

from copy import deepcopy
from importlib.metadata import entry_points, version
import os
import time

import torch

from .artifacts import digest
from .native_panel import PLUGIN, begin, engines, finish, make_record, validate_ids
from .pilot import append


def sgl_options(method, paths, *, two_slots=False):
    if type(two_slots) is not bool:
        raise ValueError("Select the original engine or the two-slot queue")
    if method not in ("target", "dspine"):
        raise ValueError("Unknown SGLang arm")
    cfg = dict(model_path=paths["target"], tp_size=1, dtype="bfloat16", page_size=1,
               context_length=8192, mem_fraction_static=.65, random_seed=42,
               attention_backend="flashinfer", max_running_requests=4,
               cuda_graph_bs_decode=[1, 2, 4], skip_tokenizer_init=True,
               disable_radix_cache=True, trust_remote_code=False, log_level="warning")
    if two_slots:
        cfg.update(max_running_requests=2, cuda_graph_bs_decode=[1, 2])
    if method == "dspine":
        cfg.update(speculative_algorithm="DSPINE", speculative_draft_model_path=paths[method],
                   speculative_num_draft_tokens=16)
    return cfg


SGL_PACKAGES = {"sglang": "0.5.20", "sglang-dspine": "0.1.0", "sglang-kernel": "0.4.7",
                "torch": "2.13.0+cu129", "flashinfer-python": "0.6.18"}


def check_plugin():
    expected = SGL_PACKAGES
    packages = {k: version(k) for k in expected}
    plugins = [e.value for e in entry_points(group="sglang.srt.plugins") if e.name == "dspine"]
    if (packages != expected or plugins != ["sglang_dspine.plugin:register"]
            or os.getenv("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK")
            or os.environ.get("HPML_DSPINE_SOURCE") != PLUGIN):
        raise ValueError(f"Unexpected plugin or native dependencies: {packages}, {plugins}")
    return packages


def sgl_usage(meta, length, method):
    rounds = meta.get("spec_verify_ct", 0)
    generated = meta.get("spec_num_proposed_drafts", 0)
    hits = meta.get("spec_num_correct_drafts", 0)
    if method == "dspine":
        if (not 0 <= hits <= generated or rounds * 15 != generated
                or not 0 <= rounds <= length or length > 1 and rounds == 0):
            raise ValueError(f"Missing or inconsistent DSpine usage: {rounds}, {generated}, {hits}")
    elif method != "target" or any((rounds, generated, hits)):
        raise ValueError("Unexpected drafting in ordinary Qwen")
    return dict(rounds=rounds, proposed=generated, accepted=hits)


class Sglang:
    def __init__(self, name, paths, info, *, two_slots=False):
        import sglang
        self.name = name
        cfg = sgl_options(name, paths, two_slots=two_slots)
        info.update(packages=check_plugin(), options=deepcopy(cfg), plugin=PLUGIN,
                    kernel_sha=os.environ["HPML_KERNEL_SHA"])
        self.engine = sglang.Engine(**cfg)

    def call(self, ids, cap, eos):
        params = dict(temperature=0., max_new_tokens=cap, stop_token_ids=eos, ignore_eos=False,
                      no_stop_trim=True, skip_special_tokens=False)
        tokens = list(ids)
        torch.cuda.synchronize()
        start = time.perf_counter()
        row = self.engine.generate(input_ids=tokens, sampling_params=params)
        output = list(row["output_ids"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        meta = row["meta_info"]
        if (tokens != ids or meta.get("prompt_tokens") != len(ids)
                or meta.get("completion_tokens") != len(output) or meta.get("cached_tokens", 0)):
            raise ValueError("SGLang returned different lengths or a cached prompt")
        return elapsed, output, sgl_usage(meta, len(output), self.name)

    def close(self):
        self.engine.shutdown()


def vllm_config(name, paths):
    from .serving import ENGINES, options
    original = "dspark" if name == "dspark-open-11" else name
    width = ENGINES[original][1]
    opts = options(original, paths["target"], paths[original] if width else None)
    if name == "dspark-open-11":
        # vLLM's DSpark query block is noncausal for both lengths.
        width = 11
        opts["speculative_config"]["num_speculative_tokens"] = width
    return width, opts


class Vllm:
    def __init__(self, name, paths, info):
        from vllm import LLM
        from ..qualify_released import peagle_build
        if (os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "1"
                or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn"):
            raise ValueError("Use the pinned V2 environment")
        self.width, opts = vllm_config(name, paths)
        packages = {k: version(k) for k in ("vllm", "torch", "transformers", "speculators")}
        info.update(packages=packages, options=deepcopy(opts), patched_build=peagle_build(packages))
        self.engine = LLM(**opts)

    def call(self, ids, cap, eos):
        from vllm import SamplingParams
        from .serving import call, check_usage, counters
        params = SamplingParams(temperature=0., max_tokens=cap, stop_token_ids=eos, detokenize=False)
        prior = counters(self.engine)
        outputs, elapsed = call(self.engine, [ids], params, eos, cap)
        width = self.width if len(outputs[0]) > 1 else 0
        usage = check_usage(prior, counters(self.engine), width)
        return elapsed, outputs[0], dict(rounds=usage["num_drafts"], proposed=usage["num_draft_tokens"],
                                         accepted=usage["num_accepted_tokens"])

    def close(self):
        self.engine.llm_engine.engine_core.shutdown(timeout=60)


def measure(args):
    data, dest, info = begin(args, args.method)
    if args.method not in engines(data["profile"]):
        raise ValueError("Engine outside the requested panel")
    family, name = args.method.split("/")
    runner = Sglang if family == "sglang" else Vllm
    engine = runner(name, data["paths"], info)
    checks = []
    try:
        for x in data["warm"]:
            _, ids, usage = engine.call(x, 32, data["eos"])
            validate_ids(ids, 32, data["eos"])
            checks.append(dict(input_digest=digest(x), output=digest(ids), **usage))
        if (name == "dspark-open-11"
                and not any(x["proposed"] > x["rounds"]*7 for x in checks)):
            raise ValueError("vLLM did not propose more than seven tokens per round")
        print("WARMUP", args.method, checks, flush=True)
        with (dest/"timing.jsonl").open("x") as out:
            for rep in range(2) if args.phase is None else (args.phase,):
                order = range(data["count"]) if not rep else reversed(range(data["count"]))
                for i in order:
                    seconds, ids, usage = engine.call(data["inputs"][i], data["cap"], data["eos"])
                    append(out, make_record(args.method, rep, i, 0, seconds, ids, data, **usage))
                print("MEASURED", args.method, rep, flush=True)
    finally:
        engine.close()
    finish(dest, info, checks)
