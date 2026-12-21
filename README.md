# HPML Final Project: Draft Depth and Branching in Speculative Decoding

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 34
- **Team Name:** Golem & Compact
- **Members:**
  - Ayo Adetayo (aa5886, GitHub: [@ayo-aa](https://github.com/ayo-aa)): Golem, Compact, controlled experiments, evaluation tools and Insomnia training
  - Anh Nguyen (ahn2130, GitHub: [@einnuian](https://github.com/einnuian)): Insomnia and Google Cloud setup, P-EAGLE notebook, and Qwen3-8B pilot
  - Pilar Maldonado (pim2109, GitHub: [@pm804](https://github.com/pm804)): single-GPU depth/width evaluation harness and T4 drafter cost benchmark
  - Quang Nguyen (qnn2102, GitHub: [@Quang-N-Nguyen](https://github.com/Quang-N-Nguyen)): P-EAGLE validation, Colab A100 unseen and concurrent studies, report, and final slides

### Contribution Statements

- **Ayo Adetayo:** I built the controlled Qwen3-8B decoder, Golem tree search, fused cache-write kernel and [Compact drafter](training/reuse/compact.py). I designed the [depth and branching experiments](https://github.com/einnuian/inference-optimization/pull/17) to isolate each optimization’s effect on GPU time and built the [held-out evaluation panel and graders](https://github.com/einnuian/inference-optimization/pull/18) for quality checks. I implemented [matched training and checkpoint recovery](https://github.com/einnuian/inference-optimization/pull/24) for Compact, DSpine, DSpark and DFlash, ran the Insomnia benchmarks and tracked the results in [Weights & Biases](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/team34-comparisons-v1). I led the Insomnia study from baseline measurement and profiling (steps 01–03) through optimization (steps 04–05), remeasurement, validation and analysis (steps 06–08).
- **Anh Nguyen:** I set up Google Cloud and Insomnia, ran EAGLE on our setup (`SETUP_EAGLE.md`, `SETUP_NOTEBOOK.md`), and ran the Qwen3-8B pilot (`peagle_ffn.ipynb`). I also drafted the initial README and slides for workflow steps 01 and 02.
- **Pilar Maldonado:** I built the single-GPU depth and width evaluation harness (`peagle_fair_play.py` branch) and the Tesla T4 drafter cost benchmark (`peagle_ffn_t4_cost_bench.ipynb`). I led workflow steps 02 and 06 to measure drafter step cost and analyze throughput and concurrency results.
- **Quang Nguyen:** I built the P-EAGLE validation notebook (`peagle_ffn.ipynb`) and ran the Colab A100 unseen and concurrent serving studies (`training/reuse/colab_heldout_eval.py`, `training/reuse/colab_concurrent_eval.py`, `colab_heldout_dspine_a100.ipynb`). I updated the IEEE report (`deliverables/Team34_HPML_Final_Report.pdf`) and presentation (`deliverables/Team34_HPML_Final_Presentation.pptx`) for workflow steps 02, 06, 07, and 08.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/einnuian/inference-optimization |
| Experiment-tracking dashboard (public) | https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines |
| Technical blog post | https://quang-n-nguyen.github.io/inference-optimization |
| Technical blog post (bonus) | https://quang-n-nguyen.github.io/inference-optimization |
| Final report | [`deliverables/Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) ([source](deliverables/Team34_HPML_Final_Report.tex)) |
| Final presentation | [`deliverables/Team34_HPML_Final_Presentation.pptx`](deliverables/Team34_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are identical to the files uploaded to CourseWorks.

---

## 1. Problem Statement

Speculative decoding speeds up language model inference by letting a small drafter propose several tokens that the target model verifies in one pass. Because single-request decoding on Qwen3-8B is memory-bandwidth bound, checking dozens of candidate tokens takes nearly the same time as checking one. Under a fixed verification budget, however, parallel drafters such as DSpine still spend every slot on a single fixed-length chain, leaving both longer horizons and backup branches unused.

We hold model weights fixed to measure how much draft depth and branching each contribute across tasks and serving loads. With **Golem**, our controlled verifier and best-first tree search, we extend frozen DSpine from 15 to 31 positions without retraining and test whether the same search transfers to **Compact**, a lightweight drafter trained from scratch. Every method matches greedy Qwen3-8B token for token.

---

## 2. Model and Setup

- **Model:** Frozen [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (BF16, Apache-2.0) paired with Tencent's [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16), alongside released `DSpark`, `DFlash`, and `xPress` baselines and our custom lightweight drafter (**Compact**).
- **Framework:** PyTorch, Transformers, and Triton (pinned dependencies in [`requirements.txt`](requirements.txt)).
- **Datasets:**
  - Development suites: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) math problems (MIT) and a ten-benchmark mix spanning math, code, chat, and news ([`benchmarks/manifest.json`](benchmarks/manifest.json)).
  - Compact distillation corpus: Qwen3-8B responses to [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) prompts (Apache-2.0).
  - Unseen A100 evaluation: official GSM8K test problems (MIT), HumanEval coding tasks (MIT), and MT-Bench first turns (Apache-2.0), plus unseen GSM8K test questions for concurrent serving.
- **What we built:** A controlled Qwen verifier, **Golem** best-first tree search, retraining-free DSpine horizon extension (`15 -> 23 -> 31`), a fused cache-write kernel, the **Compact** drafter with optional branch lookup, and reproducible A100 unseen and concurrent evaluation harnesses.
- **Hardware:** Columbia Insomnia (`NVIDIA L40`, `L40S`, `RTX A6000`, `H100 PCIe`, `L4`, `T4`) and Google Colab Pro+ (`NVIDIA A100-SXM4-40GB`).

---

## 3. Baseline and Optimizations

- **Baseline:** *Serial Qwen* decodes one token per target pass in our controlled verifier (Section 4).
- **Verification headroom:** In our P-EAGLE pilot ([`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5), target verification took nearly the entire cycle, and both the L40 width sweep ([`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv)) and L4 operator trace ([Section 6.5](#65-profiling)) show that checking 32 candidate tokens takes barely longer than checking one.
- **Main idea:** Spend those extra verification rows on longer paths where the drafter stays right, and on backup branches where it may diverge early, without changing any output tokens.

| Idea | Optimization | Expected effect | Measured effect |
| --- | --- | --- | --- |
| Verify many tokens per pass to eliminate serial calls | DSpine `Chain 15` | Not recorded | 8.18x over serial Qwen (L40) |
| Keep backup branches to recover from early draft mistakes | 31-node `Tree 15` | Not recorded | 10.96% less GPU time than `Chain 15` (L40) |
| Extend DSpine beyond 15 tokens when long drafts match | Depth 15 -> 23, 31 nodes | 17.81% fewer calls (CPU replay) | 16.44% fewer calls, 14.61% less GPU time (L40) |
| Fuse cache updates to trim per-call overhead | Fused cache-write kernel | Not recorded | 2.66% less GPU time (L40, halved-score tree) |
| Train a tiny conditional drafter that plugs into Golem | Compact (68.25M) + tree & lookup | Not recorded | 2.642x chain -> 3.505x tree+lookup (A6000) |
| Test whether the depth-vs-branching split holds out of sample | 2x2 Shapley panel (192 unseen prompts) | Math favors depth; chat favors branches | Math splits evenly; chat is 115.9% branching (A100) |
| Test whether higher memory bandwidth preserves tree gains under load | `C=1`, `6x4`, `1x24` with `Chain 15` (A100) | Lower batched tree penalty than A6000 | `Tree 31` leads at every load on A100 |

---

## 4. Results Summary

The table below compares serial Qwen with **Golem** (frozen DSpine, 31 candidate nodes, depth 31) and fused cache writes on the same L40, alongside our mixed-task, Compact, and memory summaries.

| Metric | Baseline | Optimized | Change | Source |
| --- | ---: | ---: | ---: | --- |
| Correct answers (GSM8K dev, 8x2) | 16/16 | 16/16 | None (exact) | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Latency per request (p50, L40) | 5.347 s | 0.481 s | -91.0% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput (GSM8K dev, L40) | 42.73 tok/s | 466.67 tok/s | **10.92x** | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| GPU time per correct answer (L40) | 5.607 s | 0.513 s | -90.8% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Qwen calls after prefill (L40) | 3,818 | 240 | -93.7% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput, 30 mixed prompts (A6000, d15) | 41.55 tok/s | 180.06 tok/s | **4.33x** | [`a6000-14373871.csv`](measurements/results/qwen3-draft-reuse/a6000-14373871.csv) |
| Compact `Chain 7` vs. Tree+Branch (A6000) | 115.61 tok/s | 153.38 tok/s | **+32.7%** (`-24.62%` GPU-s; 3.505x AR) | [Chain](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/j14454824-f8393cacc00cb) · [Tree with branch lookup](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/j14454824-7cee86f3b5a3a) |
| Compact early training, updates 2–64 (L40S) | 168.00 s (local DSpine) | 99.57 s (Compact) | -40.73% | [DSpine](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/tr3d4369b62a4a5e058) · [Compact](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/trac6d80d8d447030bd) |
| Peak GPU memory (A100 unseen / concurrent) | — | 18.95 GiB / 21.66 GiB | Fits 40 GB GPU | [`receipt.json`](measurements/results/qwen3-heldout192-a100/receipt.json), [`concurrent-receipt.json`](measurements/results/qwen3-concurrent-a100/concurrent-receipt.json) |
| Model size (BF16 weights) | Qwen3-8B (~16.4 GB) | +DSpine (2.5 GB) / +Compact (~137 MB) | +15.2% / +0.8% | Hugging Face / 68.25M params |

**Measurement protocol:** Every prompt runs twice after GPU warmup, reversing prompt and method order on the second pass. Timings synchronize on CUDA completion and include prefill, drafting, verification, and cache updates while excluding model loading and tokenization.

**Summary:** On L40 math, Golem speeds up Qwen3-8B by an order of magnitude without changing a single output token, and the depth-versus-branching split holds across unseen math, code, and chat prompts on A100.

### Unseen Prompts on A100

We evaluate the full five-arm Shapley factorial (`AR`, `Chain 15`, `Chain 31`, `Tree 15`, `Tree 31`) on unseen official prompts on one A100. Every speculative attempt matches serial Qwen token for token with zero repeat drift. Because raw token rates vary across GPU families, compare within-GPU speedups rather than raw throughput across cards. Full tables and confidence intervals live in [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/) (preliminary run: [`measurements/results/qwen3-heldout-a100/`](measurements/results/qwen3-heldout-a100/)).

| Unseen benchmark (A100) | Serial Qwen | Best DSpine arm | Speedup (95% CI) | Exact | Quality (unchanged) | Shapley Depth / Branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K test (96x2) | 75.62 tok/s | `Tree 31`: 584.80 tok/s | **7.73x** (7.33x–8.15x) | 192/192 | 164/192 (85.4%) | **48.7% / 51.3%** |
| HumanEval (48x2) | 72.90 tok/s | `Tree 31`: 342.63 tok/s | **4.70x** (4.28x–5.17x) | 96/96 | 48/96 raw / 78/96 ext. | **18.6% / 81.4%** |
| MT-Bench (48x2) | 75.73 tok/s | `Tree 15`: 246.96 tok/s | **3.26x** (3.09x–3.47x) | 96/96 | unjudged | **-15.9% / 115.9%** |

### Concurrent Serving on A100

We compare `Qwen AR`, `Chain 15`, `Chain 31`, and `Tree 31` on unseen GSM8K test questions under single, grouped four-slot, and continuous-refill burst arrivals on one A100. Every attempt matches serial Qwen token for token with identical accuracy. Full latency breakdowns live in [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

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
├── requirements.txt                 # pinned Python dependencies
├── SETUP_EAGLE.md                   # EAGLE setup notes
├── SETUP_NOTEBOOK.md                # notebook setup notes
├── training/
│   ├── reuse/                       # decoders, tree search, Compact, Colab A100 evals, Slurm scripts
│   ├── cluster/                     # data, checkpoint, and runtime setup jobs
│   └── *.py                         # corpus preparation and earlier reserve-state drafter
├── benchmarks/                      # evaluation prompts, sources, licenses, manifest.json
├── baselines/                       # serving-engine setup (SGLang, vLLM) and W&B tracking docs
├── tests/                           # unit and parity tests
├── tools/                           # Slurm job-definition builders
├── peagle_ffn.ipynb                 # P-EAGLE pilot notebook
├── peagle_ffn_t4_cost_bench.ipynb   # drafter cost benchmark (T4)
├── colab_heldout_dspine_a100.ipynb  # Colab A100 unseen & concurrent runner
├── measurements/
│   ├── results/
│   │   ├── figures/                 # heldout192_a100_shapley.png, concurrent_a100_throughput.png
│   │   ├── qwen3-draft-reuse/       # Insomnia CSV results
│   │   ├── qwen3-l4-trace/          # L4 operator trace (profile.txt, trace.json)
│   │   ├── qwen3-heldout-a100/      # preliminary A100 unseen run
│   │   ├── qwen3-heldout192-a100/   # 192-prompt A100 Shapley panel
│   │   └── qwen3-concurrent-a100/   # concurrent A100 serving panel
│   └── report/                      # midpoint report and slides
├── reports/                         # auxiliary LaTeX benchmark report
└── deliverables/                    # Team34_HPML_Final_Report.pdf, Team34_HPML_Final_Report.tex, Team34_HPML_Final_Presentation.pptx
```

`training/reuse/` holds the code, configs, and scripts corresponding to `src/`, `configs/`, and `scripts/` in the generic course template.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/einnuian/inference-optimization.git
cd inference-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On Insomnia, `training/setup_baseline_runtime.sh` installs the same stack alongside DeepSpec:

```bash
bash training/setup_baseline_runtime.sh "$HPML_TRAIN_ROOT" "$(command -v python3.12)"
```

**Requirements:** Python 3.11+, CUDA 12.6+, and a single GPU with at least 40 GB memory.

### 6.2 Data

Datasets and model checkpoints are not committed.

- **Insomnia cluster:** Follow [`baselines/insomnia.md`](baselines/insomnia.md) and [stage a release](training/reuse/README.md#run-and-verify), then submit `peers.sbatch`, `acquire_teacher.sbatch`, `acquire_released.sbatch`, and `math_panel.sbatch`.
- **Single-GPU A100:** `colab_heldout_eval.py prepare-assets` downloads GSM8K, HumanEval, and MT-Bench directly from Hugging Face.

### 6.3 Baseline and Optimized Runs

- **Insomnia (L40 headline):** Runs serial Qwen and each DSpine depth on one GPU.

```bash
sbatch --gres=gpu:l40:1 --output="$study/logs/%x-%j.log" \
    training/reuse/native.sbatch depth 8 "$panel"
```

- **Single-GPU A100:** Run [`colab_heldout_dspine_a100.ipynb`](colab_heldout_dspine_a100.ipynb) on Colab, or invoke the scripts directly:

```bash
python3 -m training.reuse.colab_heldout_eval prepare-assets --root "$ROOT"
python3 -m training.reuse.colab_heldout_eval run --root "$ROOT" --out "$OUT_HELDOUT" --gsm8k 96 --humaneval 48 --mtbench 48 --repeats 2
python3 -m training.reuse.colab_heldout_eval score --root "$ROOT" --out "$OUT_HELDOUT" --gsm8k 96 --humaneval 48 --mtbench 48
python3 -m training.reuse.colab_concurrent_eval run --root "$ROOT" --out "$OUT_CONCUR" --repeats 2
```

### 6.4 Evaluation

Insomnia jobs score answers and write `totals.csv`. Export per-request rows or run unit tests with:

```bash
python3 -m training.reuse.export_attempts --root "$HPML_TRAIN_ROOT" \
    --study "$panel" --folder "$folder" --out attempts.csv

python3 -B -m unittest tests/test_colab_heldout.py -v
```

### 6.5 Profiling

Main timings synchronize on CUDA stage boundaries, supplemented by one operator trace of Qwen3-8B on an NVIDIA L4.

| Measurement | Where | How to rerun |
| --- | --- | --- |
| Draft, check, and overhead per cycle (L40S) | [`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5 | Run notebook with `PILOT = True` ([`SETUP_NOTEBOOK.md`](SETUP_NOTEBOOK.md)) |
| Qwen call latency at 1, 16, and 32 tokens (L40) | [`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv) | `sbatch --gres=gpu:l40:1 training/reuse/verify_latency.sbatch` |
| Time and Qwen calls per request | [`measurements/results/qwen3-draft-reuse/`](measurements/results/qwen3-draft-reuse/) | See Section 6.3 |
| Drafter step cost by feed-forward width (T4) | [`peagle_ffn_t4_cost_bench.ipynb`](peagle_ffn_t4_cost_bench.ipynb) | Run all cells on a T4 |

**L4 operator trace (no CUDA graphs; do not compare raw times with L40).** Files: [`profile.txt`](measurements/results/qwen3-l4-trace/profile.txt) and [`trace.json`](measurements/results/qwen3-l4-trace/trace.json).

| Tokens per call | GPU time | Change vs. 1 token | Kernels running | Gaps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 ms | — | 66.1 ms (97.4%) | 1.7 ms |
| 16 | 69.3 ms | +2.1% | 67.7 ms (97.8%) | 1.6 ms |
| 32 | 71.0 ms | +4.6% | 69.4 ms (97.8%) | 1.6 ms |

Matrix multiplies dominate kernel time while inter-kernel gaps stay tiny. Open [`trace.json`](measurements/results/qwen3-l4-trace/trace.json) in https://ui.perfetto.dev, or record a fresh trace with:

```bash
python -m training.reuse.profile_qwen --root "$HPML_TRAIN_ROOT" --out "$HOME/qwen-profile"
```

**T4 drafter cost:** Halving the P-EAGLE feed-forward width removes a large share of weights while cutting step time only modestly (measured with random weights for cost alone).

### 6.6 Quickstart Headline Result

Run either command without a GPU to recompute our headline results from committed CSVs:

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

# 2. A100 unseen 192-prompt summary
python3 - <<'PY'
import csv
for r in csv.DictReader(open("measurements/results/qwen3-heldout192-a100/totals.csv")):
    if r["method"] in ("target/serial", "dspine/graph-15", "dspine/graph-tree-best31-d31-first31-flex-shared", "dspine/graph-tree-best31-flex-shared"):
        print(f"{r['task']:10s} {r['method']:48s} {float(r['tokens_s']):6.2f} tok/s ({float(r['speedup_vs_serial']):.2f}x) exact={r['exact']}/{r['attempts']}")
PY
```

**Checkpoints:** Download [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16) from Hugging Face. **Compact** trains locally via `training/reuse/` and is not hosted online.

---

## 7. Experiment Tracking

- **Dashboard:** https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines
- **Platform:** Weights & Biases
- **[Compare Golem and Compact in W&B](https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines/runs/team34-comparisons-v1)**. The tables group methods by GPU, workload, runtime and concurrency. Each row includes its W&B run ID. The training table compares updates 2–64 on one L40S for all four local drafters.
- **Run tags.** Filter by `baseline` and `optimized` within the same run group. Use `golem` or `compact` for inference, `experiment-a` for matched training and `diagnostic` for exploratory checks. The `output-differences` tag flags runs where generated tokens differ from the reference.
- **Measurement dates.** The `retrospective` tag identifies records imported from saved results. W&B timestamps and run durations describe the import. Use the recorded GPU seconds, output tokens per second and optimizer update times to compare performance.
- **Inference CSVs:** Paired baseline-vs-optimized inference measurements live under [`measurements/results/qwen3-draft-reuse/`](measurements/results/qwen3-draft-reuse/), [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/), and [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

---

## 8. Correctness and Trade-Offs

**Exact-output check:** Every speculative response is checked token for token against greedy serial Qwen on the same GPU with zero tolerance. Across all controlled Insomnia and Colab A100 runs, speculative outputs match serial Qwen identically with unchanged task accuracy and zero repeat drift (differences against stock Transformers come only from BF16 rounding order on near-tied logits).

**Main findings:**

- **Task predictability shapes the best draft:** On unseen A100 prompts, depth and branching contribute evenly on math, branching accounts for most of the gain on code, and extending chains past 15 without branches slows every open-ended MT-Bench prose category (figure below).
- **Tree search transfers beyond DSpine:** Golem improves mixed-task throughput on both DSpine and DSpark, and speeds up our small Compact drafter on RTX A6000 at fixed depth without retraining, with optional branch lookup helping mostly on repetitive text.
- **Hardware bandwidth sets the concurrency trade-off:** With four active requests, a 32-row tree asks Qwen to verify 128 tokens at once. On RTX A6000, that added per-call cost outweighs the calls saved by branching, so shorter chains edge ahead; on A100, roughly twice the memory bandwidth keeps `Tree 31` fastest across single, grouped, and burst loads (figure below).
- **Overhead and early-training limits:** Drafter weights add GPU memory overhead, and a tree that saves no calls runs slightly slower than a chain. Early local DSpark and DFlash baselines stayed below `1x` because their predictions had not converged after too few optimizer updates, not because of verifier overhead.

![Unseen 192-prompt A100 results and Shapley attribution](measurements/results/figures/heldout192_a100_shapley.png)

![Concurrent A100 throughput across C=1, 6x4, and 1x24](measurements/results/figures/concurrent_a100_throughput.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Claude Code) | Explained code, branches, and reports to a team member | None | Cross-checked explanations against repository source files, git branches, and measurement CSVs, and verified the bottleneck directly with an L4 operator trace |
| Claude (Claude Code) | Drafted the initial `README.md` from reports, code, and CSV files | `README.md`, all sections except contribution statements | Reviewed and edited across team commits and pull-request review; verified every metric, command, and file path against committed CSVs, L4 trace logs, and quickstart recomputation |
| Google Antigravity (Gemini) | Helped write and debug Colab A100 scripts, unit tests, LaTeX edits, slide figures, and prose revisions | `colab_heldout_eval.py`, `colab_concurrent_eval.py`, `test_colab_heldout.py`, `Golem-Compact.tex`, `Team34_HPML_Final_Presentation.pptx`, `README.md` | Unit tests, HumanEval grader control, exact-match audits, CSV recomputation, clean TeX build, link checks, and visual QA |
| Codex with Astra | Codex with Astra assisted with research testing and novelty checking, performance interpretation, experimental analysis setup, and cluster setup. | Insomnia workflows, Golem and Compact experiments, manuscript drafting and revisions, TikZ figures, presentation drafts and speaker notes, W&B imports and README revisions | Compared reported results with saved measurement files, checked output agreement, verified training progress from checkpoint records and read back the imported W&B metrics. |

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

**Contact:** Open a GitHub Issue at https://github.com/einnuian/inference-optimization/issues.
