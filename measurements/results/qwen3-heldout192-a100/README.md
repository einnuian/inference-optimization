# Unseen 192-Prompt Held-Out Confirmation (Google Colab A100)

This experiment completes Slide 14 Next Step #01: evaluating frozen `tencent/Qwen3-8B-DSpine-b16` on the **192-prompt unseen test panel** (**96 GSM8K official test** + **48 HumanEval** + **48 MT-Bench first turns**, zero dev overlap) using the exact 2×2 depth × branching Shapley factorial (`AR`, `C_15`, `C_31`, `T_15`, `T_31`) with the controlled `CacheQwen` decoder on one **NVIDIA A100-SXM4-40GB**.

## Setup and Verification

| Setting | Value |
| --- | --- |
| Hardware | Google Colab Pro+, 1× `NVIDIA A100-SXM4-40GB` (39.5 GiB, driver `580.82.07`) |
| Software | PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`, Transformers `5.10.2` |
| Target / drafter | `Qwen/Qwen3-8B` @ `b968826` / `tencent/Qwen3-8B-DSpine-b16` @ `3b1e69d` |
| Decoding | Batch size 1, greedy, BF16, `enable_thinking=False`, `max_new_tokens=2048`, `kv_capacity=3072` |
| Protocol | `heldout-colab-a100-v2`: 2 reversed repeats per prompt, 5 arms, **1,920 total attempts** |
| Wall time / peak VRAM | `2,655.68 s` (44.26 min) / `18.95 GiB` allocated |
| Verification | `1,920/1,920` exact token matches, `0` repeat path drifts, HumanEval canonical control `48/48` (`negative_control=code_fail`) |

Do **not** compare absolute tokens/s directly against Insomnia L40/L40S/A6000 results; compare within-GPU speedups and paired percentage savings.

## Results Summary

All speculative attempts (1,536/1,536) stopped naturally and matched `target/serial` bit-for-bit.

| Task (attempts, tokens) | Arm | Exact | Quality | OTPS | Speedup | Calls | $\tau_{\mathrm{out}}$ | p50 (s) | p95 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K test (192, 56,860) | `AR` | 192/192 | 164/192 (85.4%) | 75.62 | 1.00× | 56,668 | 1.00 | 3.620 | 6.603 |
| GSM8K test (192, 56,860) | `C_15` | 192/192 | 164/192 (85.4%) | 470.08 | 6.22× | 5,848 | 9.69 | 0.575 | 1.159 |
| GSM8K test (192, 56,860) | `C_31` | 192/192 | 164/192 (85.4%) | 519.69 | 6.87× | 4,996 | 11.34 | 0.490 | 1.090 |
| GSM8K test (192, 56,860) | `T_15` | 192/192 | 164/192 (85.4%) | 522.75 | 6.91× | 4,910 | 11.54 | 0.518 | 0.991 |
| GSM8K test (192, 56,860) | **`T_31`** | **192/192** | **164/192 (85.4%)** | **584.80** | **7.73×** | **4,302** | **13.17** | **0.452** | **0.957** |
| HumanEval (96, 6,538) | `AR` | 96/96 | 48/96 raw, 78/96 ext. | 72.90 | 1.00× | 6,442 | 1.00 | 0.820 | 1.733 |
| HumanEval (96, 6,538) | `C_15` | 96/96 | 48/96 raw, 78/96 ext. | 324.36 | 4.45× | 778 | 8.28 | 0.190 | 0.340 |
| HumanEval (96, 6,538) | `C_31` | 96/96 | 48/96 raw, 78/96 ext. | 327.21 | 4.49× | 734 | 8.78 | 0.195 | 0.335 |
| HumanEval (96, 6,538) | `T_15` | 96/96 | 48/96 raw, 78/96 ext. | 338.65 | 4.65× | 694 | 9.28 | 0.178 | 0.316 |
| HumanEval (96, 6,538) | **`T_31`** | **96/96** | **48/96 raw, 78/96 ext.** | **342.63** | **4.70×** | **680** | **9.47** | **0.187** | **0.337** |
| MT-Bench (96, 41,990) | `AR` | 96/96 | unjudged | 75.73 | 1.00× | 41,894 | 1.00 | 4.385 | 14.841 |
| MT-Bench (96, 41,990) | `C_15` | 96/96 | unjudged | 212.37 | 2.80× | 10,186 | 4.11 | 1.421 | 6.813 |
| MT-Bench (96, 41,990) | `C_31` | 96/96 | unjudged | 204.57 | 2.70× | 10,078 | 4.16 | 1.461 | 7.216 |
| MT-Bench (96, 41,990) | **`T_15`** | **96/96** | **unjudged** | **246.96** | **3.26×** | **8,216** | **5.10** | **1.249** | **5.701** |
| MT-Bench (96, 41,990) | `T_31` | 96/96 | unjudged | 245.57 | 3.24× | 8,208 | 5.10 | 1.228 | 5.748 |

Grade breakdowns (identical across all arms):
- **GSM8K:** `164 correct`, `22 wrong`, `6 invalid_box`.
- **HumanEval:** raw `48 correct`, `44 code_syntax`, `2 code_fail`, `2 code_runtime`; markdown-fence-stripped `78 correct`, `14 code_fail`, `4 code_runtime`.
- **MT-Bench:** `96 unjudged` (no LLM judge run).

## Two-Factor Shapley Decomposition ($C_{15} \to T_{31}$)

| Task | Prompts | $\Delta$ (GPU-s) | Depth $D$ (share, 95% CI) | Branch $B$ (share, 95% CI) | $D>B$ | $B>D$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K test | 96 | 23.729 | 11.544 (48.7% [42.5, 54.6]) | 12.185 (51.3% [45.4, 57.5]) | 54/96 | 42/96 |
| HumanEval | 48 | 1.075 | 0.200 (18.6% [−27.2, 51.9]) | 0.875 (81.4% [48.1, 127.2]) | 22/48 | 26/48 |
| MT-Bench | 48 | 26.737 | −4.250 (−15.9% [−19.3, −12.6]) | 30.987 (115.9% [112.6, 119.3]) | 6/48 | 42/48 |

Files: `totals.csv`, `comparisons.csv`, `shapley.csv`, `gsm8k-96-a100.csv`, `humaneval-48-a100.csv`, `mtbench-48-a100.csv`, `receipt.json`.
