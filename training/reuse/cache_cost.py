"""Keep all draft proposals fixed while testing fused Qwen cache writes on scored answers."""
from __future__ import annotations

import re

from .artifacts import digest
from .grouped_qwen import CacheQwen
from .pilot import run_one
from .verify_latency import create, prepare_prefix
from .verify_requests import POLICIES

PREFIXES = (63, 2047)


def attach(methods, checks, net, warm, eos):
    """Reuse the same captured drafts and compare a second decoder on the same Qwen weights."""
    original = methods["target", "serial"][0]
    cached = create(net, CacheQwen)
    drafts = {p: methods["dspine", p][1] for p in POLICIES[1:]}
    decoders = {"original": original, "cache": cached}
    checks["cache_prefixes"] = []
    history = warm[0][1]
    for n in PREFIXES:
        prompt = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        prepare_prefix(decoders, drafts, prompt)
        checks["cache_prefixes"].append(n)
    for (key, policy), (target, draft) in list(methods.items()):
        if target is not original:
            raise ValueError("The cache comparison requires a common verifier")
        name = key+"-cache"
        methods[name, policy] = cached, draft
        ids = [run_one(cached, draft, policy, prompt, 32, eos, audit=True)["ids"] for _, prompt in warm]
        checks["outputs"][name+"/"+policy] = [digest(x) for x in ids]
    validate_checks(checks)


def validate_checks(checks):
    if (checks.get("cache_prefixes") != list(PREFIXES)
            or len(checks["outputs"]["target/serial"]) != 2
            or any(row != checks["outputs"]["target/serial"] for row in checks["outputs"].values())):
        raise ValueError("Changed warmup outputs or missing cache equivalence checks")


def validate_records(records, count):
    """Require identical answers and paths across both code paths and both repeats."""
    for i in range(count):
        expected = records["target/serial"][0, i]["ids"]
        for policy in POLICIES:
            key = "target" if policy == "serial" else "dspine"
            path = None
            for tag in ("", "-cache"):
                for rep in (0, 1):
                    row = records[key+tag+"/"+policy][rep, i]
                    if row["ids"] != expected or not re.fullmatch("[a-f0-9]{64}", row.get("trace", "")):
                        raise ValueError("The controlled answers differ or a trace is missing")
                    observed = (row["rounds"], row["accepted"], row["trace"])
                    if path is not None and observed != path:
                        raise ValueError("The cache write changed the proposal path")
                    path = observed
