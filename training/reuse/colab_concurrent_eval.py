"""Concurrent inference benchmark (C=1, 6x4 grouped, 1x24 continuous refill) on Colab A100.

Directly addresses Slide 14 Next Step #02 and Golem-Compact.tex Table tab:group by
comparing Qwen AR, DSpine Chain 15 (the missing control in tab:group), Golem Chain 31,
and Golem Tree 31 on 24 unseen GSM8K official test questions (6 length-stratified groups
of 4, 2 reversed repeats) using the repository's exact PairedQwen + packet_decode path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from . import colab_heldout_eval as h

PROTOCOL = "concurrent-colab-a100-v1"
CAPACITY = 2496  # matches training/reuse/packet_layout.py CAPACITY
CAP = 2048

METHODS = (
    ("target/serial", (1, False)),
    ("dspine/graph-15", (16, False)),
    ("dspine/graph-31", (32, False)),
    ("dspine/graph-tree-best31-d31-first31-flex-shared", (32, True)),
)
USED_LAYOUTS = tuple(layout for _, layout in METHODS)


def run_refill(engine, inputs, drafts, layout, cap, eos, *, audit=False, clock=time.perf_counter, sync=None):
    """All N requests arrive at t=0; up to 4 active slots refill immediately in order."""
    import torch
    from .packet_decode import proposal
    from .paired_decode import start, verify_blocks
    from .tree import audit_tree

    if sync is None:
        sync = torch.cuda.synchronize
    width, routed = layout
    n = len(inputs)
    active = {}
    owners, admitted, calls_info, records = [], [], [], []
    first = [None] * n
    done = [None] * n

    def stamp(arr, idx):
        if arr[idx] is not None:
            raise ValueError("Duplicate host timestamp")
        arr[idx] = clock() - before

    def finish(owner):
        stamp(done, active[owner][0])

    sync()
    before = clock()
    while active or len(records) < n:
        for owner in range(4):
            while owner not in active and len(records) < n:
                i = len(records)
                owners.append(owner)
                admitted.append(clock() - before)
                q = start(engine, owner, inputs[i], drafts[owner], cap, eos,
                          first=lambda _, j=i: stamp(first, j))
                records.append(q)
                if q.active(cap, eos):
                    active[owner] = (i, q)
                else:
                    stamp(done, i)
        if not active:
            break
        batch = [active[o][1] for o in sorted(active)]
        items = [proposal(engine, q, width, routed) for q in batch]
        verify_blocks(engine, batch, items, cap, eos, True, audit, finish)
        active = {o: v for o, v in active.items() if v[1].active(cap, eos)}
        calls_info.append(len(batch))
    sync()
    elapsed = clock() - before
    if len(records) != n or any(t is None for t in first) or any(t is None for t in done):
        raise ValueError("A request failed to start or finish")
    for q in records:
        if audit:
            audit_tree(q.steps, q.answer, eos, cap)
        if len(q.answer) != 1 + sum(v[2] for v in q.steps):
            raise ArithmeticError("Token count mismatch")
    return {
        "seconds": elapsed,
        "first": first,
        "ready": done,
        "admitted": admitted,
        "calls": len(calls_info),
        "ids": [q.answer for q in records],
        "steps": [q.steps for q in records],
    }


def summarize_concurrent(
    out_dir: Path,
    gsm_items: list[h.EvalItem],
    tokenizer,
    eos: list[int],
    raw_groups: list[dict],
    receipt: dict,
) -> tuple[list[dict], list[dict], list[dict]]:
    eos_set = set(eos)
    item_map = {it.index: it for it in gsm_items}
    grade_cache: dict[tuple[int, tuple[int, ...]], str] = {}
    req_rows: list[dict] = []

    # Reference serial token IDs from single-request repeat 0
    ref_ids: dict[int, list[int]] = {}
    for g in raw_groups:
        if g["mode"] == "single" and g["method"] == "target/serial" and g["repeat"] == 0:
            idx = g["indices"][0]
            ref_ids[idx] = g["ids"][0]

    for g in raw_groups:
        mode = g["mode"]
        method = g["method"]
        rep = g["repeat"]
        for slot, idx in enumerate(g["indices"]):
            it = item_map[idx]
            ids = g["ids"][slot]
            stopped = bool(ids and ids[-1] in eos_set)
            ckey = (idx, tuple(ids))
            if ckey not in grade_cache:
                text = tokenizer.decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                grade_cache[ckey] = h.score_gsm8k(text, it.gold, stopped)
            ttft_s = g["first"][slot]
            end_s = g["ready"][slot]
            n_tok = len(ids)
            tpot_s = (end_s - ttft_s) / (n_tok - 1) if n_tok > 1 else 0.0
            exact = int(ids == ref_ids[idx])
            req_rows.append(
                {
                    "mode": mode,
                    "method": method,
                    "repeat": rep,
                    "group_id": g["group_id"],
                    "prompt_id": it.id,
                    "index": idx,
                    "stratum": it.stratum,
                    "output_tokens": n_tok,
                    "group_seconds": g["seconds"],
                    "group_calls": g["calls"],
                    "slot": slot,
                    "ttft_ms": 1000.0 * ttft_s,
                    "tpot_ms": 1000.0 * tpot_s,
                    "completion_s": end_s,
                    "admitted_ms": 1000.0 * g["admitted"][slot] if "admitted" in g else 0.0,
                    "stopped": int(stopped),
                    "grade": grade_cache[ckey],
                    "exact": exact,
                }
            )

    totals_rows: list[dict] = []
    comp_rows: list[dict] = []
    method_names = [m for m, _ in METHODS]

    for mode in ("single", "group4", "refill24"):
        mg = [g for g in raw_groups if g["mode"] == mode]
        ar_sec = sum(g["seconds"] for g in mg if g["method"] == "target/serial")
        for mname in method_names:
            sub_g = [g for g in mg if g["method"] == mname]
            sub_r = [r for r in req_rows if r["mode"] == mode and r["method"] == mname]
            if not sub_g:
                continue
            tot_sec = sum(g["seconds"] for g in sub_g)
            tot_calls = sum(g["calls"] for g in sub_g)
            tot_tok = sum(r["output_tokens"] for r in sub_r)
            n_exact = sum(r["exact"] for r in sub_r)
            n_ok = sum(1 for r in sub_r if r["grade"] == "correct")
            otps = tot_tok / tot_sec if tot_sec > 0 else float("nan")
            mean_ttft = sum(r["ttft_ms"] for r in sub_r) / len(sub_r)
            mean_adm = sum(r["admitted_ms"] for r in sub_r) / len(sub_r)
            mean_tpot = sum(r["tpot_ms"] for r in sub_r) / len(sub_r)
            p95_s = h.percentile([r["completion_s"] for r in sub_r], 0.95)
            totals_rows.append(
                {
                    "mode": mode,
                    "method": mname,
                    "attempts": len(sub_r),
                    "exact": n_exact,
                    "correct": n_ok,
                    "output_tokens": tot_tok,
                    "gpu_seconds": tot_sec,
                    "otps": otps,
                    "speedup_vs_ar": ar_sec / tot_sec if tot_sec > 0 else float("nan"),
                    "gpu_s_per_correct": tot_sec / n_ok if n_ok > 0 else "",
                    "batched_calls": tot_calls,
                    "ms_per_call": 1000.0 * tot_sec / tot_calls if tot_calls > 0 else float("nan"),
                    "mean_ttft_ms": mean_ttft,
                    "mean_admitted_ms": mean_adm,
                    "mean_tpot_ms": mean_tpot,
                    "p95_completion_s": p95_s,
                }
            )

        if mode in ("single", "group4"):
            # Paired bootstrap over prompts (single) or groups of 4 (group4)
            unit_ids = sorted({g["group_id"] for g in mg})
            for cand in method_names[1:]:
                for ref in ("target/serial", "dspine/graph-15"):
                    if cand == ref:
                        continue
                    c_sec = [sum(g["seconds"] for g in mg if g["method"] == cand and g["group_id"] == u) for u in unit_ids]
                    r_sec = [sum(g["seconds"] for g in mg if g["method"] == ref and g["group_id"] == u) for u in unit_ids]
                    strata = ["all"] * len(unit_ids)
                    if mode == "single":
                        strata = [item_map[int(u)].stratum for u in unit_ids]
                    ci = h.stratified_bootstrap_ci(strata, c_sec, r_sec, trials=10000, seed=20261214)
                    comp_rows.append(
                        {
                            "mode": mode,
                            "method": cand,
                            "reference": ref,
                            "units": len(unit_ids),
                            "saved_pct": ci["saved_pct"],
                            "saved_low_pct": ci["saved_low_pct"],
                            "saved_high_pct": ci["saved_high_pct"],
                            "speedup": ci["speedup"],
                            "speedup_low": ci["speedup_low"],
                            "speedup_high": ci["speedup_high"],
                        }
                    )

    (out_dir / "concurrent-a100-requests.csv").write_text(h.export_csv(req_rows))
    (out_dir / "concurrent-a100-totals.csv").write_text(h.export_csv(totals_rows))
    (out_dir / "concurrent-a100-comparisons.csv").write_text(h.export_csv(comp_rows))
    h.write_json(out_dir / "concurrent-receipt.json", receipt)
    return req_rows, totals_rows, comp_rows


def cmd_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from .artifacts import read, snapshot, source, target_model
    from .graphdraft import GraphDraft, GraphTree
    from .packet_checks import challenges, products
    from .packet_decode import generate, measure
    from .packet_layout import shapes
    from .paired_qwen import PairedQwen
    from .rivals import load_rival

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False

    meta = h.gpu_metadata()
    meta["protocol"] = PROTOCOL
    meta["capacity"] = CAPACITY
    print("GPU:", json.dumps(meta, indent=2), flush=True)

    source(args.root)
    qwen_path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True, trust_remote_code=False)
    eos_list = sorted(read(qwen_path / "generation_config.json")["eos_token_id"])
    eos_set = set(eos_list)

    repo_root = Path(__file__).resolve().parents[2]
    gsm_all, _, _, panel_meta = h.build_unseen_items(
        repo_root, args.root / "heldout-data", n_gsm8k=96, n_humaneval=0, n_mtbench=0
    )
    gsm_items = gsm_all[:24]  # 6 length-stratified quartets (interleaved q0..q3)
    print("Using 24 unseen GSM8K test prompts (first 6 quartets of 96-panel):",
          [x.id for x in gsm_items[:8]], "...", flush=True)

    def encode(text: str):
        ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        return torch.tensor([ids], dtype=torch.long, device="cuda")

    prompts = [encode(it.message) for it in gsm_items]
    warm_base = [encode(text) for text in h.WARM_PROMPTS]
    warm = warm_base + [torch.cat([a, b], 1) for a, b in (warm_base, warm_base[::-1])]
    max_p = max(t.size(1) for t in prompts + warm)
    if max_p + args.cap + 63 > CAPACITY:
        raise ValueError(f"Prompt length {max_p} exceeds PairedQwen CAPACITY {CAPACITY}")
    print(f"Max prompt tokens={max_p}, PairedQwen capacity={CAPACITY}", flush=True)

    net = target_model(qwen_path, disable_mmap=True)
    parts, dspine_rev = load_rival(args.root, "dspine", net)
    meta["dspine_revision"] = dspine_rev

    with torch.inference_mode():
        engine = PairedQwen(net, CAPACITY, fixed=True, owners=4, row_limit=128)
        for bank in engine.banks:
            bank.uniform_norm = bank.uniform_silu = True
        for layout in USED_LAYOUTS:
            for blocks in shapes(engine, *layout):
                engine.capture(blocks)
            print("CAPTURED LAYOUT", layout, "total graphs:", len(engine.graphs), flush=True)

        prod_checks = products(engine)
        grp_checks = challenges(engine, warm, USED_LAYOUTS)
        print(f"QUALIFIED PairedQwen: {len(prod_checks)} products, {len(grp_checks)} group checks", flush=True)

        drafts: dict[str, list] = {"target/serial": [None] * 4}
        for mname, (_, routed) in METHODS[1:]:
            policy = mname.split("/", 1)[1]
            cls = GraphTree if routed else GraphDraft
            ds = [cls(parts, "dspine", policy, net, CAPACITY) for _ in engine.banks]
            for d in ds:
                d.capture()
            drafts[mname] = ds
            print("DRAFTER READY", mname, flush=True)

        # Warmup exact-token parity check across C=1 and C=4
        warm_ref = None
        for mname, layout in METHODS:
            batch, _ = generate(engine, warm, drafts[mname], layout, 64, eos_set, audit=True)
            for pr, item in zip(warm, batch):
                (alone,), _ = generate(engine, [pr], drafts[mname][:1], layout, 64, eos_set, audit=True)
                if alone != item:
                    raise ArithmeticError(f"C=1 vs C=4 warmup mismatch for {mname}")
            ids = [x for x, _ in batch]
            if warm_ref is None:
                warm_ref = ids
            elif ids != warm_ref:
                raise ArithmeticError(f"Warmup tokens differ from serial for {mname}")
        print("WARMUP PARITY PASSED (all 4 methods, C=1 and C=4)", flush=True)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        raw_groups: list[dict] = []
        raw_path = args.out / "concurrent_raw.jsonl"
        with raw_path.open("w") as stream:
            # 1. C=1 single requests (24 x 2 reversed repeats)
            for rep in range(args.repeats):
                idxs = list(range(len(prompts))) if rep % 2 == 0 else list(reversed(range(len(prompts))))
                for i in idxs:
                    order = list(METHODS)
                    random.Random(20261214 + i).shuffle(order)
                    if rep % 2:
                        order.reverse()
                    for mname, layout in order:
                        res = measure(engine, [prompts[i]], drafts[mname][:1], layout, args.cap, eos_set)
                        rec = {"mode": "single", "method": mname, "repeat": rep,
                               "group_id": str(i), "indices": [i], **res}
                        raw_groups.append(rec)
                        stream.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        stream.flush()
                print(f"[single] repeat {rep} done ({len(idxs)} prompts)", flush=True)

            # 2. C=4 grouped (6 groups of 4, barrier between groups, 2 reversed repeats)
            groups = [list(range(s, s + 4)) for s in range(0, len(prompts), 4)]
            for rep in range(args.repeats):
                g_order = list(enumerate(groups))
                if rep % 2:
                    g_order.reverse()
                for gid, idxs in g_order:
                    order = list(METHODS)
                    random.Random(20261215 + gid).shuffle(order)
                    if rep % 2:
                        order.reverse()
                    batch = [prompts[i] for i in idxs]
                    summary_line = []
                    for mname, layout in order:
                        res = measure(engine, batch, drafts[mname], layout, args.cap, eos_set)
                        rec = {"mode": "group4", "method": mname, "repeat": rep,
                               "group_id": f"g{gid}", "indices": idxs, **res}
                        raw_groups.append(rec)
                        stream.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        stream.flush()
                        toks = sum(len(x) for x in res["ids"])
                        short = mname.split("/")[-1].replace("graph-tree-best31-d31-first31-flex-shared", "T31")
                        summary_line.append(f"{short}:{toks/res['seconds']:.0f}")
                    print(f"[group4 r{rep} g{gid}] " + " | ".join(summary_line), flush=True)

            # 3. C=4 continuous refill (1x24, all arrive at t=0, 2 reversed method orders)
            for rep in range(args.repeats):
                order = list(METHODS) if rep % 2 == 0 else list(reversed(METHODS))
                summary_line = []
                for mname, layout in order:
                    res = run_refill(engine, prompts, drafts[mname], layout, args.cap, eos_set)
                    rec = {"mode": "refill24", "method": mname, "repeat": rep,
                           "group_id": "all24", "indices": list(range(len(prompts))), **res}
                    raw_groups.append(rec)
                    stream.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    stream.flush()
                    toks = sum(len(x) for x in res["ids"])
                    short = mname.split("/")[-1].replace("graph-tree-best31-d31-first31-flex-shared", "T31")
                    summary_line.append(f"{short}:{toks/res['seconds']:.0f}")
                print(f"[refill24 r{rep}] " + " | ".join(summary_line), flush=True)

        wall_s = time.perf_counter() - t0
        peak_bytes = int(torch.cuda.max_memory_allocated())

    receipt = {
        "hardware": meta,
        "panel_ids": [x.id for x in gsm_items],
        "panel_digest": h.json_digest([x.id for x in gsm_items]),
        "product_checks": len(prod_checks),
        "group_checks": len(grp_checks),
        "eval_wall_seconds": wall_s,
        "peak_gpu_bytes": peak_bytes,
    }
    req_rows, totals_rows, comp_rows = summarize_concurrent(
        args.out, gsm_items, tok, eos_list, raw_groups, receipt
    )
    mismatches = sum(1 for r in req_rows if r["exact"] != 1)
    receipt["exact_match_failures"] = mismatches
    h.write_json(args.out / "concurrent-receipt.json", receipt)

    print("\n=== CONCURRENT TOTALS ===", flush=True)
    print(h.export_csv(totals_rows), flush=True)
    print("=== CONCURRENT COMPARISONS ===", flush=True)
    print(h.export_csv(comp_rows), flush=True)
    if mismatches != 0:
        raise SystemExit(f"ERROR: {mismatches} exact token mismatches detected!")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--root", type=Path, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--cap", type=int, default=CAP)
    pr.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
