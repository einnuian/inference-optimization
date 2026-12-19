# Unseen Held-Out Test Confirmation on Google Colab A100

This run addresses the main generalization limits noted in the project README and final presentation (Slide 14, Next Step #2): all prior GSM8K headline numbers used eight training-split development questions on Columbia Insomnia L40/L40S/A6000 GPUs. Here we evaluate the exact same controlled `CacheQwen` decoder (fused attention-cache writes, fixed-tile BF16 matmul, Triton best-first tree search) and pinned weights on **unseen official test prompts** across two domains (**32 GSM8K official test questions** + **32 HumanEval official Python tasks**) on a **second GPU class (NVIDIA A100-SXM4-40GB)**.

## Setup and Provenance

| Setting | Value |
| --- | --- |
| Hardware | Google Colab Pro+, 1× `NVIDIA A100-SXM4-40GB` (39.5 GiB, driver `580.82.07`) |
| Software | Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`, Transformers `5.10.2` |
| Target model | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` (BF16, SDPA, `allow_tf32=False`) |
| Drafter | `tencent/Qwen3-8B-DSpine-b16` @ `3b1e69d0354f9281fd6d9e3ca0cbf39c8185db63` |
| Decoding | Batch size 1, greedy, `enable_thinking=False`, `max_new_tokens=2048`, `kv_capacity=3072` |
| Protocol | `heldout-colab-a100-v1`: 2 repeats per prompt with reversed prompt and method order |
| Eval wall time / peak VRAM | 472.89 s (7.88 min) / 18.91 GiB allocated |
| Reproducibility | `exact_match_failures=0` (640/640), `repeat_path_drifts=0`, HumanEval canonical control `32/32` (`negative_control=code_fail`) |

**Prompt selection & exclusion (zero dev overlap):**
- **GSM8K official test** (`1,319` problems, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`): excluded `gsm8k/test/0..7` (8) and checked against `training/released_dev32.json` and `benchmarks/inputs/trial-first-three.jsonl` (exact normalized match or 12-word span, 0 additional overlaps). Selected **8 per character-length quartile = 32 questions** (`panel_digest`: `4dd6a7a20fd730cc1fa897a177fe73b5f969eb6c356101c16b190cfade6014f2`). Prompt length: 57–142 tokens; output length: 168–538 tokens (mean 282.1).
- **HumanEval official test** (`164` tasks, SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`): excluded `HumanEval/0..7` (8) and checked against the same dev files (0 additional overlaps). Selected **8 per character-length quartile = 32 tasks** (`panel_digest`: `55598035d4b182ab0b05e4904c989315e59e001b39eca2805c2c3bdcf19f2b40`). Prompt length: 77–313 tokens; output length: 6–133 tokens (mean 59.2).

Do **not** compare absolute tokens/s directly against the Insomnia L40 headline (`42.73 → 466.67 tok/s`), because the A100 has higher HBM bandwidth (`75.56 tok/s` serial Qwen baseline vs. `42.73 tok/s` on L40) and runs a different PyTorch/Triton/CUDA stack. Compare relative speedups and paired percentage savings within the same GPU allocation.

## Results Summary

All five arms use the same `CacheQwen` verifier with fused attention-cache writes. Every attempt (64/64 per arm per benchmark) stopped naturally and returned bit-identical output token IDs to `target/serial`.

### GSM8K Official Test (32 unseen questions × 2 repeats = 64 attempts, 18,052 output tokens)

| Method | Exact | Correct | Throughput | Speedup | p50 latency | GPU-s / 1k tok | GPU-s / correct | Qwen calls | τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target/serial` | 64/64 | 58/64 (90.6%) | 75.56 tok/s | 1.00× | 3.324 s | 13.234 s | 4.119 s | 17,988 | 1.00 |
| `dspine/graph-15` (chain, d=15) | 64/64 | 58/64 (90.6%) | 495.90 tok/s | 6.56× | 0.548 s | 2.017 s | 0.628 s | 1,738 | 10.38 |
| DSpine 31-node tree, d=15 | 64/64 | 58/64 (90.6%) | 538.68 tok/s | 7.13× | 0.485 s | 1.856 s | 0.578 s | 1,500 | 12.03 |
| DSpine 31-node tree, d=23 | 64/64 | 58/64 (90.6%) | 605.14 tok/s | 8.01× | 0.435 s | 1.652 s | 0.514 s | 1,312 | 13.76 |
| **DSpine 31-node tree, d=31** | **64/64** | **58/64 (90.6%)** | **613.31 tok/s** | **8.12×** | **0.428 s** | **1.630 s** | **0.507 s** | **1,286** | **14.04** |

Grade breakdown across all arms (identical outputs): `58 correct`, `4 wrong`, `2 invalid_box`.

### HumanEval Official Test (32 unseen tasks × 2 repeats = 64 attempts, 3,790 output tokens)

| Method | Exact | Raw pass@1 | Extracted pass@1 | Throughput | Speedup | p50 latency | GPU-s / 1k tok | GPU-s / raw correct | Qwen calls | τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `target/serial` | 64/64 | 24/64 (37.5%) | 44/64 (68.8%) | 72.57 tok/s | 1.00× | 0.825 s | 13.781 s | 2.176 s | 3,726 | 1.00 |
| `dspine/graph-15` (chain, d=15) | 64/64 | 24/64 (37.5%) | 44/64 (68.8%) | 278.47 tok/s | 3.84× | 0.206 s | 3.591 s | 0.567 s | 530 | 7.11 |
| DSpine 31-node tree, d=15 | 64/64 | 24/64 (37.5%) | 44/64 (68.8%) | 291.40 tok/s | 4.02× | 0.176 s | 3.432 s | 0.542 s | 472 | 7.99 |
| **DSpine 31-node tree, d=23** | **64/64** | **24/64 (37.5%)** | **44/64 (68.8%)** | **294.84 tok/s** | **4.06×** | **0.177 s** | **3.392 s** | **0.536 s** | **464** | **8.12** |
| DSpine 31-node tree, d=31 | 64/64 | 24/64 (37.5%) | 44/64 (68.8%) | 293.70 tok/s | 4.05× | 0.176 s | 3.405 s | 0.538 s | 464 | 8.12 |

Grade breakdown across all arms (identical outputs): raw verbatim `24 correct`, `30 code_syntax`, `10 code_fail`; after stripping markdown code fences `44 correct`, `20 code_fail`, `0 code_syntax`. All 30 raw syntax errors occurred because Qwen3-8B wrapped Python continuations in markdown fences.

## Paired Stratified Bootstrap Comparisons (10,000 draws, seed `20261212`)

Positive `GPU time saved` means the candidate method used less GPU time than the reference. Whole prompts (both repeats together) are resampled within the 4 character-length quartiles.

| Task | Comparison (candidate vs. reference) | Prompt wins | Calls saved | GPU time saved (95% CI) | Speedup (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| GSM8K | Tree d=31 vs. `target/serial` | 32/32 | 92.85% | 87.68% (86.82% to 88.50%) | 8.12× (7.59× to 8.70×) |
| GSM8K | Tree d=15 vs. Chain d=15 (branching) | 29/32 | 13.69% | 7.94% (5.67% to 9.99%) | 1.09× (1.06× to 1.11×) |
| GSM8K | Tree d=23 vs. Tree d=15 (depth 15→23) | 31/32 | 12.53% | 10.98% (8.90% to 13.17%) | 1.12× (1.10× to 1.15×) |
| GSM8K | Tree d=31 vs. Tree d=23 (depth 23→31) | 15/32 | 1.98% | 1.33% (−0.14% to 2.83%) | 1.01× (1.00× to 1.03×) |
| HumanEval | Tree d=23 vs. `target/serial` | 32/32 | 87.55% | 75.39% (73.24% to 77.21%) | 4.06× (3.74× to 4.39×) |
| HumanEval | Tree d=15 vs. Chain d=15 (branching) | 19/32 | 10.94% | 4.44% (1.72% to 7.44%) | 1.05× (1.02× to 1.08×) |
| HumanEval | Tree d=23 vs. Tree d=15 (depth 15→23) | 12/32 | 1.69% | 1.17% (−0.89% to 3.12%) | 1.01× (0.99× to 1.03×) |
| HumanEval | Tree d=31 vs. Tree d=23 (depth 23→31) | 8/32 | 0.00% | −0.39% (−1.22% to 0.47%) | 1.00× (0.99× to 1.00×) |

## Key Takeaways

1. **Exact confirmation of the L40 depth finding on unseen math prompts and an A100:** Extending DSpine from depth 15 → 23 delivers a statistically significant **10.98% GPU time saving** (95% CI 8.90% to 13.17%, 31/32 wins), while depth 23 → 31 yields only **1.33%** (CI crosses zero).
2. **Domain dependence of draft depth:** On shorter Python code completions (HumanEval, mean 59.2 output tokens), branching still yields a statistically significant **4.44% GPU time saving** over the chain (95% CI 1.72% to 7.44%), but depth extension beyond 15 saturates (`τ ≈ 8.12`, 464 calls for both d=23 and d=31; 95% CIs cross zero).
3. **Zero-tolerance correctness preserved:** Every speculative attempt across both benchmarks (512/512 non-baseline requests) matched `target/serial` token-for-token with identical accuracy (`58/64` GSM8K, `24/64` raw / `44/64` extracted HumanEval).

## Files and Quickstart Verification

- [`gsm8k-a100.csv`](gsm8k-a100.csv) — 320 per-request records (32 × 2 × 5)
- [`humaneval-a100.csv`](humaneval-a100.csv) — 320 per-request records (32 × 2 × 5)
- [`totals.csv`](totals.csv) — aggregate metrics per task and method
- [`comparisons.csv`](comparisons.csv) — 10,000-draw stratified paired bootstrap CIs
- [`receipt.json`](receipt.json) — hardware/software metadata, panel digests, grader control, qualification checks, and audit counts

Recompute the headline numbers locally without a GPU:

```bash
python3 - <<'PY'
import csv
for name, best in [("gsm8k", "dspine/graph-tree-best31-d31-first31-flex-shared"),
                   ("humaneval", "dspine/graph-tree-best31-d23-flex-shared")]:
    rows = list(csv.DictReader(open(f"measurements/results/qwen3-heldout-a100/{name}-a100.csv")))
    def tot(m):
        r = [x for x in rows if x["method"] == m]
        return sum(float(x["seconds"]) for x in r), sum(int(x["output_tokens"]) for x in r), sum(int(x["exact"]) for x in r)
    bs, bt, _ = tot("target/serial")
    fs, ft, fe = tot(best)
    print(f"{name}: {bt/bs:.2f} -> {ft/fs:.2f} tok/s ({bs/fs:.2f}x), exact {fe}/64")
PY
```

To reproduce on Colab A100, run [`colab_heldout_dspine_a100.ipynb`](../../../colab_heldout_dspine_a100.ipynb) (calls [`training/reuse/colab_heldout_eval.py`](../../../training/reuse/colab_heldout_eval.py)).
