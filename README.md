# HPML Final Project: Draft Depth and Branching in Speculative Decoding with Golem and Compact

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 34
- **Team Name:** Golem & Compact
- **Members:**
  - Ayo Adetayo (aa5886, GitHub: [@ayo-aa](https://github.com/ayo-aa)): controlled decoder, tree search, Compact training, cluster workflows and measurements
  - Anh Nguyen (ahn2130, GitHub: [@einnuian](https://github.com/einnuian)): Insomnia & GCP setup, P-EAGLE feed-forward notebook, Qwen3-8B pilot run
  - Pilar Maldonado (pim2109, GitHub: [@pm804](https://github.com/pm804)): single-GPU depth/width evaluation harness, T4 drafter cost benchmark
  - Quang Nguyen (qnn2102, GitHub: [@Quang-N-Nguyen](https://github.com/Quang-N-Nguyen)): P-EAGLE validation, Colab A100 held-out (192-prompt) & concurrent (24-prompt) studies, 6-page IEEE report and presentation updates

### Contribution Statements

- **Ayo Adetayo:** *(to be filled by Ayo Adetayo before submission — see presentation Slide 17 summary)*
- **Anh Nguyen:** I set up the initial environment on GCP and Insomnia, and ran EAGLE on our own set up. I was responsible for the Qwen3-8B pilot run. I also prepared the README and presentation slides for the project.
- **Pilar Maldonado:I was responsible for the initial evaluation and single GPU depth experiment. I also ran a fair play baseline and a small T4 experiment for FFN compression. 
- **Quang Nguyen:** I developed the P-EAGLE notebook with extended validation (`peagle_ffn.ipynb`). For the final evaluation, I built and executed the Google Colab A100 unseen held-out confirmations (`training/reuse/colab_heldout_eval.py`, `colab_heldout_dspine_a100.ipynb`, `tests/test_colab_heldout.py`)—spanning the preliminary 32+32 run (`measurements/results/qwen3-heldout-a100/`) and the full 192-prompt Shapley factorial panel (`96` GSM8K test, `48` HumanEval, `48` MT-Bench; `measurements/results/qwen3-heldout192-a100/`)—and the 24-question concurrent serving benchmark with the missing `DSpine Chain 15` control (`training/reuse/colab_concurrent_eval.py`; `measurements/results/qwen3-concurrent-a100/`). I also integrated those results, revised the final report (`deliverables/Golem-Compact.tex` / `deliverables/Team34_HPML_Final_Report.pdf`) to meet the 6-page IEEE submission format, and updated the finalized 18-slide presentation (`deliverables/Team34_HPML_Final_Presentation.pptx`).

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/einnuian/inference-optimization |
| Experiment-tracking dashboard (public) | https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines |
| Final report | [`deliverables/Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) ([source](deliverables/Golem-Compact.tex)) |
| Final presentation | [`deliverables/Team34_HPML_Final_Presentation.pptx`](deliverables/Team34_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **inference** for Qwen3-8B (single-request and low-concurrency serving) and also measure **drafter training** efficiency for a smaller custom drafter (**Compact**). Standard autoregressive decoding invokes the full 8.2B-parameter model once per generated token, making inference **memory-bandwidth** bound because weights must be read from GPU HBM on every sequential call. Speculative decoding lets a lightweight drafter propose multiple tokens that Qwen verifies in one pass, reducing sequential calls while preserving greedy outputs token for token. We investigate how draft depth, tree branching, and drafter design interact across workloads (math, code, open-ended chat) and hardware (L40, L40S, RTX A6000, H100, and A100).

---

## 2. Model and Setup

- **Model:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (frozen, 8.2B parameters, BF16, Apache-2.0). Primary drafter: Tencent's released [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16) (2.5 GB). We also evaluate released `DSpark`, `DFlash`, and `xPress`, and train our own 68.25M-parameter drafter, **Compact**.
- **Framework:**
  - Insomnia cluster: `PyTorch 2.9.1+cu126`, `Transformers 5.10.2`, `Triton 3.5.1`, CUDA 12.6 (see [`requirements.txt`](requirements.txt)).
  - Google Colab Pro+ A100: `PyTorch 2.14.1+cu130`, `Transformers 5.10.2`, `Triton 3.8.0`, CUDA 13.0.
- **Dataset:**
  - Development & headline evaluation: 8 and 24 questions from the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) training split (MIT).
  - Mixed development evaluation: 30 prompts, 3 from each of 10 benchmarks ([`benchmarks/manifest.json`](benchmarks/manifest.json)).
  - Compact training corpus: 18,618 Qwen3-8B replies to [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) prompts (Apache-2.0).
  - Unseen held-out confirmation (Colab A100): 192 official prompts with zero prior/dev overlap — **96 GSM8K test** (MIT), **48 HumanEval** (MIT), and **48 MT-Bench first turns** (Apache-2.0).
  - Concurrent serving confirmation (Colab A100): **24 unseen GSM8K test** questions.
- **Changes from the upstream implementation:** custom Qwen decoder and verifier (`PairedQwen`), tree search over conditional drafter scores (**Golem**), un-retrained DSpine depth extension (`15 -> 23 -> 31`), fused attention-cache write kernel, **Compact** drafter with rank-128 conditional readout and branch lookup, and Colab A100 held-out/concurrent evaluation harnesses.
- **Hardware:** Columbia Insomnia cluster (`1x NVIDIA L40 48 GB`, `L40S 48 GB`, `RTX A6000 48 GB`, `H100 PCIe 80 GB`, `L4 23 GB` trace, `T4 16 GB` FFN cost bench) and Google Colab Pro+ (`1x NVIDIA A100-SXM4-40GB`).

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** *serial Qwen*, generating one token per call in our decoder: **42.73 tokens/s** on one L40 (batch size 1, greedy decoding, 3,818 calls after prefill for 3,834 output tokens).
- **Bottleneck:** **memory bandwidth**, paid once per sequential Qwen call. Stage-level timings and an L4 operator trace ([Section 6.5](#65-profiling)) support this diagnosis:
  - **Qwen dominates the cycle.** In our Qwen3-8B pilot (P-EAGLE drafter, L40S), verification took 30.30 of 35.10 ms per cycle (86%); drafting took 4.29 ms (12%) and other work 0.51 ms (1%). Source: [`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5.
  - **Extra tokens per call are nearly free.** One Qwen call took 23.30 ms for 1 token, 24.25 ms for 16, and 25.00 ms for 32 (L40, +7.3% for 32x width). Source: [`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv).
  - **Operator trace confirms flat width scaling.** On an L4, a 32-token call took 4.6% more GPU time than a 1-token call, kernels ran 97.4%–97.8% of each call, and matrix multiplies (`_dot`) accounted for 98.2% of kernel time (single sample per width; does not measure memory bandwidth directly).
  - **Implication:** accept more tokens per verification call without changing greedy outputs. The P-EAGLE pilot confirmed only 1.36 tokens/cycle (1.03x speedup).

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Checking several tokens per call removes most sequential calls | DSpine chain of 15 | Not recorded | 8.18x throughput over serial Qwen (L40) |
| Alternative tokens recover from early drafter mismatches | Tree of 31 candidates, depth 15 | Not recorded | 10.96% less GPU time than chain 15 (L40) |
| Fully accepted drafts leave headroom for deeper paths | Depth 15 -> 23, same 31 candidates | 17.81% fewer calls (CPU replay) | 16.44% fewer calls, 14.61% less GPU time (L40) |
| Separate normalize, rotate, and store steps add per-call cost | Fused cache writes | Not recorded | 2.66% less GPU time (L40, tree with halved scores) |
| A smaller custom drafter reduces training time and transfers Golem | Compact (68.25M) + tree & branch lookup | Not recorded | 2.642x chain (2.304 H100 GPU-h) -> 3.505x tree+lookup (A6000) |
| Unseen prompts reproduce workload-dependent depth vs. branching | Exact 2x2 Shapley factorial (192 unseen prompts) | Math favors depth; chat favors branching | GSM8K 48.7% depth / 51.3% branch (`-19.62%`); MT-Bench `-15.9%` / `115.9%` (A100) |
| Higher HBM bandwidth preserves tree wins under concurrency | `C=1`, `6x4`, `1x24` with `Chain 15` control (24 unseen GSM8K) | Smaller per-call penalty than A6000 | `Tree 31` saves `18.50%` (`C=1`), `9.10%` (`6x4`), `7.35%` (`1x24`) vs `Chain 15` (A100) |

---

## 4. Results Summary

Baseline is serial Qwen. Headline optimized method is DSpine with 31 candidates and depth 31 (`Golem`). Both use fused cache writes on the same L40.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | ---: | ---: | ---: | --- |
| Correct answers (GSM8K dev, 8x2) | 16/16 | 16/16 | None (exact) | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Latency per request (p50, L40) | 5.347 s | 0.481 s | -91.0% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput (GSM8K dev, L40) | 42.73 tok/s | 466.67 tok/s | **10.92x** | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| GPU time per correct answer (L40) | 5.607 s | 0.513 s | -90.8% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Qwen calls after prefill (L40) | 3,818 | 240 | -93.7% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput, 30 mixed prompts (A6000, d15) | 41.55 tok/s | 180.06 tok/s | **4.33x** | [`a6000-14373871.csv`](measurements/results/qwen3-draft-reuse/a6000-14373871.csv) |
| Compact Chain 7 vs. Tree+Branch (A6000) | 115.61 tok/s | 153.38 tok/s | **+32.7%** (`-24.62%` GPU-s; 3.505x AR) | [`Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) |
| Compact early training time, updates 2–64 (L40S) | 168.00 s (local DSpine) | 99.57 s (Compact) | -40.73% | [`Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) |
| Peak GPU memory (A100 held-out / concurrent) | — | 18.95 GiB / 21.66 GiB | Fits 40 GB GPU | [`receipt.json`](measurements/results/qwen3-heldout192-a100/receipt.json), [`concurrent-receipt.json`](measurements/results/qwen3-concurrent-a100/concurrent-receipt.json) |
| Model size (BF16 weights) | Qwen3-8B (~16.4 GB) | +DSpine (2.5 GB) / +Compact (~137 MB) | +15.2% / +0.8% | Hugging Face / 68.25M params |

**Measurement method:** two runs per prompt with prompt and method order reversed in the second pass. Each method runs warmup iterations first, and timings synchronize on CUDA completion. Reported decode times include prefill and drafting and exclude model loading and tokenization.

**Headline result:** Tree-based speculative decoding with deeper DSpine drafts (`Golem`) raised Qwen3-8B throughput from 42.73 to 466.67 tokens/s (10.92x) on one L40 with exact token-for-token output equality on GSM8K development questions, and generalized to 192 unseen A100 prompts (1,920/1,920 exact matches) with a 19.62% GPU-time saving over `Chain 15` on GSM8K test and 14.01% on MT-Bench first turns.

### Unseen Held-Out Confirmation — 192 Prompts (Google Colab A100)

Exact 2x2 Shapley factorial (`AR`, `C_15`, `C_31`, `T_15`, `T_31`) on **192 unseen official prompts** (zero prior/dev overlap, 2 reversed repeats, **1,920/1,920 exact token matches**, `0` repeat path drifts) on one `NVIDIA A100-SXM4-40GB`. Compare within-GPU speedups rather than raw tok/s against L40/L40S/A6000. Full tables and 95% CIs: [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/) (preliminary 32+32 run: [`measurements/results/qwen3-heldout-a100/`](measurements/results/qwen3-heldout-a100/)).

| Unseen benchmark (A100) | Serial Qwen | Best DSpine arm | Speedup (95% CI) | Exact | Quality (unchanged) | Shapley Depth / Branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K test (96x2) | 75.62 tok/s | `T_31`: 584.80 tok/s | **7.73x** (7.33x–8.15x) | 192/192 | 164/192 (85.4%) | **48.7% / 51.3%** |
| HumanEval (48x2) | 72.90 tok/s | `T_31`: 342.63 tok/s | **4.70x** (4.28x–5.17x) | 96/96 | 48/96 raw / 78/96 ext. | **18.6% / 81.4%** |
| MT-Bench (48x2) | 75.73 tok/s | `T_15`: 246.96 tok/s | **3.26x** (3.09x–3.47x) | 96/96 | unjudged | **-15.9% / 115.9%** |

### Concurrent Serving with `DSpine Chain 15` (Google Colab A100)

Benchmarked `Qwen AR`, `Chain 15`, `Chain 31`, and `Tree 31` on **24 unseen GSM8K test questions** (2 reversed repeats, **576/576 exact token matches**, `44/48` correct per arm) using `PairedQwen` on one `NVIDIA A100-SXM4-40GB`. Full tables and TTFT/TPOT/p95 metrics: [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

| Arrival mode (A100) | `Qwen AR` | `Chain 15` | `Chain 31` | `Tree 31` | `Tree 31` vs `Chain 15` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single (`C=1`) | 74.66 tok/s | 485.91 (6.51x) | 533.47 (7.15x) | **596.23 (7.99x)** | **-18.50%** GPU time |
| Grouped (`6x4`) | 201.40 tok/s | 806.67 (4.01x) | 807.59 (4.01x) | **887.40 (4.41x)** | **-9.10%** GPU time |
| Refill (`1x24`) | 247.42 tok/s | 883.88 (3.57x) | 864.56 (3.49x) | **953.98 (3.86x)** | **-7.35%** GPU time (+7.9% OTPS) |

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE                          # MIT License
├── requirements.txt                 # pinned versions for Insomnia (CUDA 12.6)
├── SETUP_EAGLE.md                   # EAGLE setup notes
├── SETUP_NOTEBOOK.md                # notebook setup notes
├── training/
│   ├── reuse/                       # decoders, tree search, Compact, Colab A100 evals, Slurm scripts
│   ├── cluster/                     # data, checkpoint, and runtime setup jobs
│   └── *.py                         # corpus preparation and earlier reserve-state drafter
├── benchmarks/                      # evaluation prompts, sources, licenses, manifest.json
├── baselines/                       # serving-engine setup (SGLang, vLLM) and W&B tracking docs
├── tests/                           # unit and parity tests (incl. test_colab_heldout.py)
├── tools/                           # Slurm job-definition builders
├── peagle_ffn.ipynb                 # P-EAGLE feed-forward pilot notebook
├── peagle_ffn_t4_cost_bench.ipynb   # drafter cost by feed-forward width (T4)
├── colab_heldout_dspine_a100.ipynb  # Colab A100 held-out 192-prompt & concurrent 24-prompt runner
├── measurements/
│   ├── results/
│   │   ├── figures/                 # heldout192_a100_shapley.png, concurrent_a100_throughput.png
│   │   ├── qwen3-draft-reuse/       # Insomnia L40, L40S, A6000, H100 CSVs
│   │   ├── qwen3-l4-trace/          # L4 operator trace (profile.txt, trace.json)
│   │   ├── qwen3-heldout-a100/      # preliminary 32+32 A100 held-out run
│   │   ├── qwen3-heldout192-a100/   # 192-prompt A100 Shapley factorial + receipt
│   │   └── qwen3-concurrent-a100/   # 24-prompt A100 concurrent serving + receipt
│   └── report/                      # midpoint report and slides
├── reports/                         # auxiliary LaTeX benchmark report
└── deliverables/                    # Team34_HPML_Final_Report.pdf, Golem-Compact.tex, Team34_HPML_Final_Presentation.pptx
```

`training/reuse/` holds the code, configurations, and scripts corresponding to `src/`, `configs/`, and `scripts/` in the generic course layout.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/einnuian/inference-optimization.git
cd inference-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On the Insomnia cluster, `training/setup_baseline_runtime.sh` installs the same pinned stack plus the DeepSpec source checkout:

```bash
bash training/setup_baseline_runtime.sh "$HPML_TRAIN_ROOT" "$(command -v python3.12)"
```

**Requirements:** Python 3.11 or 3.12, CUDA 12.6+ (Insomnia) or CUDA 13.0 (Colab A100), and a GPU with at least 40 GB memory for Qwen3-8B + DSpine (48 GB recommended for Insomnia scripts).

### 6.2 Data

Datasets and model checkpoints are not committed.

- **Insomnia cluster:** run `sbatch training/reuse/peers.sbatch` (DSpine and xPress checkpoints), `training/cluster/acquire_teacher.sbatch` (Qwen3-8B), `training/cluster/acquire_released.sbatch`, and `training/reuse/math_panel.sbatch` (frozen GSM8K panel). First follow [`baselines/insomnia.md`](baselines/insomnia.md) and [stage a release](training/reuse/README.md#run-and-verify).
- **Colab / single-GPU A100:** `training/reuse/colab_heldout_eval.py prepare-assets` downloads `openai/gsm8k` (MIT), `openai/openai_humaneval` (MIT), and `HuggingFaceH4/mt_bench_prompts` (Apache-2.0) directly from Hugging Face and verifies SHA-256 dataset digests.

### 6.3 Baseline and Optimized Runs

- **Insomnia (L40 headline, revision `81b3732`):** measures serial Qwen and DSpine depths on the same GPU.

```bash
sbatch --gres=gpu:l40:1 --output="$study/logs/%x-%j.log" \
    training/reuse/native.sbatch depth 8 "$panel"
```

- **Single-GPU A100 (held-out 192-prompt panel & concurrent 24-prompt serving):** open [`colab_heldout_dspine_a100.ipynb`](colab_heldout_dspine_a100.ipynb) on Colab A100, or run directly:

```bash
python3 -m training.reuse.colab_heldout_eval prepare-assets --root "$ROOT"
python3 -m training.reuse.colab_heldout_eval run --root "$ROOT" --out "$OUT_HELDOUT" --gsm8k 96 --humaneval 48 --mtbench 48 --repeats 2
python3 -m training.reuse.colab_heldout_eval score --root "$ROOT" --out "$OUT_HELDOUT" --gsm8k 96 --humaneval 48 --mtbench 48
python3 -m training.reuse.colab_concurrent_eval run --root "$ROOT" --out "$OUT_CONCUR" --repeats 2
```

### 6.4 Evaluation

Insomnia jobs score answers internally and write `totals.csv`. Export per-request rows or run unit tests for the A100 evaluation harnesses:

```bash
python3 -m training.reuse.export_attempts --root "$HPML_TRAIN_ROOT" \
    --study "$panel" --folder "$folder" --out attempts.csv

python3 -B -m unittest tests/test_colab_heldout.py -v
```

### 6.5 Profiling

We used stage-level timing with CUDA synchronization for the reported results and recorded an operator-level trace of single Qwen3-8B calls on an NVIDIA L4 (23 GB).

| Measurement | Where | How to rerun |
| --- | --- | --- |
| Draft, check, and other time per cycle (L40S, 4 MT-Bench prompts) | [`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5 | Run notebook with `PILOT = True` ([`SETUP_NOTEBOOK.md`](SETUP_NOTEBOOK.md)) |
| Time per Qwen call at 1, 16, and 32 tokens (L40) | [`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv) | `sbatch --gres=gpu:l40:1 training/reuse/verify_latency.sbatch` |
| Time and Qwen calls per request | [`measurements/results/qwen3-draft-reuse/`](measurements/results/qwen3-draft-reuse/) | See Section 6.3 |
| Drafter cost at 100%, 75%, and 50% FFN width (T4) | [`peagle_ffn_t4_cost_bench.ipynb`](peagle_ffn_t4_cost_bench.ipynb) | Run all cells on a T4 |

**Operator trace (NVIDIA L4, 23 GB).** One Qwen3-8B call per width after three warmup calls (no CUDA graphs; do not compare absolute times with L40). Files: [`profile.txt`](measurements/results/qwen3-l4-trace/profile.txt) and [`trace.json`](measurements/results/qwen3-l4-trace/trace.json).

| Tokens per call | GPU time | Change vs. 1 token | Kernels running | Gaps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 ms | — | 66.1 ms (97.4%) | 1.7 ms |
| 16 | 69.3 ms | +2.1% | 67.7 ms (97.8%) | 1.6 ms |
| 32 | 71.0 ms | +4.6% | 69.4 ms (97.8%) | 1.6 ms |

The matrix-multiply kernel `_dot` takes 199.5 ms of 203.2 ms total kernel time (98.2%); no other kernel exceeds 0.5%. Open [`trace.json`](measurements/results/qwen3-l4-trace/trace.json) in https://ui.perfetto.dev. To record a fresh trace (`--out` must be a new directory):

```bash
python -m training.reuse.profile_qwen --root "$HPML_TRAIN_ROOT" --out "$HOME/qwen-profile"
```

**Drafter cost (Tesla T4).** Halving the P-EAGLE drafter's feed-forward width removes 39% of weights but only 7%–20% of step time (measured with random weights at Llama-3.1-8B layer sizes, so it measures step cost only).

### 6.6 Quickstart: Headline Result

Both commands run in under 1 second with **no GPU required** to recompute the headline results directly from committed CSVs:

```bash
# 1. L40 headline result (8 GSM8K dev questions x 2)
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open("measurements/results/qwen3-draft-reuse/l40-14392293.csv")))
def total(method):
    r = [x for x in rows if x["method"] == method]
    return sum(float(x["seconds"]) for x in r), sum(int(x["output_tokens"]) for x in r)
bs, bt = total("target/serial")
fs, ft = total("dspine/graph-tree-best31-d31-first31-flex-shared")
print(f"L40: baseline {bt/bs:.2f} tok/s, optimized {ft/fs:.2f} tok/s, speedup {bs/fs:.2f}x")
PY
# Expected: L40: baseline 42.73 tok/s, optimized 466.67 tok/s, speedup 10.92x

# 2. A100 unseen held-out 192-prompt summary
python3 - <<'PY'
import csv
for r in csv.DictReader(open("measurements/results/qwen3-heldout192-a100/totals.csv")):
    if r["method"] in ("target/serial", "dspine/graph-15", "dspine/graph-tree-best31-d31-first31-flex-shared", "dspine/graph-tree-best31-flex-shared"):
        print(f"{r['task']:10s} {r['method']:48s} {float(r['tokens_s']):6.2f} tok/s ({float(r['speedup_vs_serial']):.2f}x) exact={r['exact']}/{r['attempts']}")
PY
```

**Checkpoints:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16) download from Hugging Face. **Compact** (68.25M parameters) is trained locally via `training/reuse/` and is not hosted externally.

---

## 7. Experiment Tracking

- **Dashboard:** https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines
- **Platform:** Weights & Biases
- **Run tags:** setup, correctness-qualification, and drafter training runs are logged under the project above (see [`baselines/tracking.md`](baselines/tracking.md)); project-owner tagging (`baseline` / `optimized`) and a saved comparison view are managed directly inside W&B.
- **Inference CSV exports:** full paired baseline-vs-optimized inference measurements live under [`measurements/results/qwen3-draft-reuse/`](measurements/results/qwen3-draft-reuse/), [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/), and [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** every speculative arm is compared against serial greedy Qwen3-8B with zero token tolerance. All 192 L40 attempts matched token for token and were graded correct. On the 30 mixed prompts, DSpine and DSpark matched serial Qwen on every attempt (matching standard Transformers on 44/60 because floating-point reduction order can flip near-tied tokens). On Google Colab A100, **1,920/1,920** held-out attempts matched serial Qwen exactly with `0` repeat path drifts, passing the **48/48** canonical HumanEval grader control (`negative_control=code_fail`), and **576/576** concurrent attempts matched exactly (`44/48` correct per arm).

**Observations:**

- **Depth vs. branching depends on workload:** on the L40 dev panel, depth 23 saved 14.61% GPU time over depth 15 (95% CI 11.67%–17.30%), while depth 31 added only 1.45%. On the 192 unseen A100 prompts, GSM8K test split nearly evenly (**48.7% depth / 51.3% branching**), HumanEval was **81.4% branching**, and MT-Bench first turns were **-15.9% depth / 115.9% branching** because extending chains to 31 without branching slowed all six prose categories (`3.0%–5.3%`, pooled `-3.81%`).
- **Branching rescues short drafts and smaller models:** on the 30 mixed prompts, a 31-candidate tree saved 12.08% GPU time for DSpine and 8.75% for DSpark; with Compact on RTX A6000, tree search plus branch lookup raised speedup from `2.642x` to `3.505x` (`-24.62%` GPU time).
- **Concurrency crossover is hardware-dependent:** on RTX A6000 (768 GB/s), `Tree 31` lost to `Chain 15` at `C=4` because each tree call cost `+30.7%` more. On A100 HBM2 (1,555 GB/s), per-call overhead dropped to `+19.3%`, keeping `Tree 31` ahead at `C=1` (`-18.50%`), `6x4` (`-9.10%`), and `1x24` burst (`-7.35%`).
- **Trade-offs:** DSpine adds a 2.5 GB checkpoint, and every extra tree candidate raises per-call verification cost. When a tree saves zero calls, it slightly regresses latency (one L40S question ran 2.29% slower).
- **What did not work:** local DSpark and DFlash checkpoints trained for only 72 updates ran slower than serial Qwen (31.82 and 33.11 vs. 41.06 tok/s on L40). Upstream decoding code gave nearly identical acceptance, pointing to insufficient training rather than decoder overhead.

![Held-out 192-prompt A100 results and Shapley attribution](measurements/results/figures/heldout192_a100_shapley.png)

![Concurrent A100 throughput across C=1, 6x4, and 1x24](measurements/results/figures/concurrent_a100_throughput.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Claude Code) | Explained the codebase, branches, and reports to a team member | None | *(to be confirmed by team member)* |
| Claude (Claude Code) | Drafted initial `README.md` from reports, code, and result files | `README.md`, all sections except contribution statements | *(to be confirmed by team member)* |
| Google Antigravity (Gemini) | Assisted writing and debugging Colab A100 evaluation scripts, unit tests, LaTeX formatting/prose edits, slide figure generation, and README template fill-out | `colab_heldout_eval.py`, `colab_concurrent_eval.py`, `test_colab_heldout.py`, `Golem-Compact.tex`, `Team34_HPML_Final_Presentation.pptx`, `README.md` | 11/11 unit tests, 48/48 canonical HumanEval control, 1,920/1,920 held-out and 576/576 concurrent exact-match audits, raw-to-CSV recomputation, 0-warning TeX compilation, link/quickstart checks, and slide-by-slide visual QA |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the [MIT](LICENSE) License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team342026hpml,
  title  = {Draft Depth and Branching in Speculative Decoding with Golem and Compact},
  author = {Adetayo, Ayo and Nguyen, Anh and Maldonado, Pilar and Nguyen, Quang},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/einnuian/inference-optimization}
}
```

**Contact:** open a GitHub Issue at https://github.com/einnuian/inference-optimization/issues.
