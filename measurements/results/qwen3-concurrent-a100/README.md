# Concurrent Inference Benchmark with `DSpine Chain 15` (Google Colab A100)

This experiment completes Slide 14 Next Step #02 and supplies the missing `DSpine Chain 15` control from `Golem-Compact.tex` Table `tab:group`. It evaluates `Qwen AR`, `DSpine Chain 15`, `Golem Chain 31`, and `Golem Tree 31` on the first **24 unseen GSM8K official test questions** (6 length-stratified quartets, 2 reversed repeats, **576 total request evaluations**) using `PairedQwen(CAPACITY=2496, fixed=True, owners=4, row_limit=128)` on one **NVIDIA A100-SXM4-40GB**.

## Setup and Verification

| Setting | Value |
| --- | --- |
| Hardware | Google Colab Pro+, 1× `NVIDIA A100-SXM4-40GB` (39.5 GiB, driver `580.82.07`) |
| Software | PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`, Transformers `5.10.2` |
| Panel | First 24 prompts of GSM8K-96 (`panel_digest`: `9ce09c7dd031c7a99767a980a3e696cf19f32e28e45baa415b52b0c75372c0e2`) |
| Arrival modes | `single` ($C=1$), `group4` ($6\times 4$ grouped barrier), `refill24` ($1\times 24$ continuous refill, 4 slots) |
| Wall time / peak VRAM | `466.21 s` (7.77 min) / `21.66 GiB` allocated |
| Verification | `15` product checks, `112` group checks, `576/576` exact token matches, `44/48` correct on every row |

## Results Summary

| Mode | Method | OTPS | Speedup | Calls | ms/call | TTFT (ms) | TPOT (ms) | P95 (s) | s/correct | Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single` ($C=1$) | `Qwen AR` | 74.66 | 1.00× | 13,288 | 13.44 | 55.2 | 13.24 | 5.503 | 4.060 | 48/48 |
| `single` ($C=1$) | `Chain 15` | 485.91 | 6.51× | 1,318 | 20.82 | 55.1 | 1.85 | 0.806 | 0.624 | 48/48 |
| `single` ($C=1$) | `Chain 31` | 533.47 | 7.15× | 1,134 | 22.04 | 55.0 | 1.67 | 0.724 | 0.568 | 48/48 |
| `single` ($C=1$) | **`Tree 31`** | **596.23** | **7.99×** | **984** | 22.73 | 55.1 | **1.47** | **0.675** | **0.508** | **48/48** |
| `group4` ($6\times 4$) | `Qwen AR` | 201.40 | 1.00× | 4,434 | 14.93 | 136.5 | 15.03 | 6.137 | 1.505 | 48/48 |
| `group4` ($6\times 4$) | `Chain 15` | 806.67 | 4.01× | 470 | 35.17 | 140.8 | 3.66 | 1.501 | 0.376 | 48/48 |
| `group4` ($6\times 4$) | `Chain 31` | 807.59 | 4.01× | 412 | 40.08 | 140.0 | 3.67 | 1.496 | 0.375 | 48/48 |
| `group4` ($6\times 4$) | **`Tree 31`** | **887.40** | **4.41×** | **358** | 41.98 | 140.2 | **3.33** | **1.373** | **0.342** | **48/48** |
| `refill24` ($1\times 24$) | `Qwen AR` | 247.42 | 1.00× | 3,450 | 15.62 | 10,363.9 | 15.45 | 26.927 | 1.225 | 48/48 |
| `refill24` ($1\times 24$) | `Chain 15` | 883.88 | 3.57× | 356 | 42.38 | 3,055.9 | 4.08 | 7.356 | 0.343 | 48/48 |
| `refill24` ($1\times 24$) | `Chain 31` | 864.56 | 3.49× | 312 | 49.44 | 3,108.2 | 4.15 | 7.460 | 0.351 | 48/48 |
| `refill24` ($1\times 24$) | **`Tree 31`** | **953.98** | **3.86×** | **264** | 52.95 | **2,851.9** | **3.77** | **6.852** | **0.318** | **48/48** |

**Key takeaway:** Unlike the smaller RTX A6000 run (where `Chain 15` narrowly edged `Tree 31` at $C=4$), on the higher-bandwidth A100 `Tree 31` leads at every load (`−18.50%` GPU time vs `Chain 15` at $C=1$, `−9.10%` at $6\times 4$, and `+7.9%` higher OTPS at $1\times 24$), whereas `Chain 31` ties `Chain 15` at $6\times 4$ and trails `Chain 15` at $1\times 24$.

Files: `concurrent-a100-totals.csv`, `concurrent-a100-comparisons.csv`, `concurrent-a100-requests.csv`, `concurrent-receipt.json`.
