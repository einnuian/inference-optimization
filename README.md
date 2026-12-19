# HPML Final Project: Draft Depth and Branching in Speculative Decoding

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 34
- **Team Name:** Golem & Compact
- **Members:**
  - Ayo Adetayo (aa5886, GitHub: [@ayo-aa](https://github.com/ayo-aa)): controlled decoder, tree search, Compact training, cluster workflows, and measurements
  - Anh Nguyen (ahn2130, GitHub: [@einnuian](https://github.com/einnuian)): Insomnia and Google Cloud setup, P-EAGLE notebook, and Qwen3-8B pilot
  - Pilar Maldonado (pim2109, GitHub: [@pm804](https://github.com/pm804)): single-GPU depth/width evaluation harness and T4 drafter cost benchmark
  - Quang Nguyen (qnn2102, GitHub: [@Quang-N-Nguyen](https://github.com/Quang-N-Nguyen)): P-EAGLE validation, Colab A100 unseen and concurrent studies, report, and final slides

### Contribution Statements

- **Ayo Adetayo:** I built the controlled Qwen3-8B decoder, Golem tree search, fused cache-write kernel, and Compact drafter (`training/reuse/`). I ran the Insomnia training and benchmark jobs (`measurements/results/qwen3-draft-reuse/`) and logged training runs to Weights & Biases across workflow steps 01–08.
- **Anh Nguyen:** I set up Google Cloud and Insomnia, ran EAGLE on our setup (`SETUP_EAGLE.md`, `SETUP_NOTEBOOK.md`), and ran the Qwen3-8B pilot (`peagle_ffn.ipynb`). I also drafted the initial README and slides for workflow steps 01 and 02.
- **Pilar Maldonado:** I built the single-GPU depth and width evaluation harness (`peagle_fair_play.py` branch) and the Tesla T4 drafter cost benchmark (`peagle_ffn_t4_cost_bench.ipynb`). I led workflow steps 02 and 06 to measure drafter step cost and analyze throughput and concurrency results.
- **Quang Nguyen:** I built the P-EAGLE validation notebook (`peagle_ffn.ipynb`) and ran the Colab A100 unseen and concurrent serving studies (`training/reuse/colab_heldout_eval.py`, `training/reuse/colab_concurrent_eval.py`, `colab_heldout_dspine_a100.ipynb`). I updated the IEEE report (`deliverables/Team34_HPML_Final_Report.pdf`) and presentation (`deliverables/Team34_HPML_Final_Presentation.pptx`) for workflow steps 02, 06, 07, and 08.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/einnuian/inference-optimization |
| Experiment-tracking dashboard (public) | https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines |
| Final report | [`deliverables/Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) ([source](deliverables/Golem-Compact.tex)) |
| Final presentation | [`deliverables/Team34_HPML_Final_Presentation.pptx`](deliverables/Team34_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are identical to the files uploaded to CourseWorks.

---

## 1. Problem Statement

Generating text one token at a time leaves modern GPUs underused: on Qwen3-8B, every decoding step reloads billions of weights from memory just to advance a single token. Speculative decoding sidesteps this memory-bandwidth bottleneck by letting a small drafter guess several future tokens that Qwen verifies together in one parallel pass. Because reading weights dominates verification, checking dozens of candidate tokens takes nearly the same time as checking one.

That flat verification cost raises a basic design question: **under a fixed verification budget, should we spend extra slots extending one deeper chain or hedging with backup branches?** We isolate this trade-off with fixed model weights through **Golem** (a controlled verifier and tree search built on parallel drafters such as DSpine) and test whether the same search transfers to **Compact** (a small drafter trained from scratch). Every optimization preserves exact token-for-token greedy equivalence with standard Qwen3-8B decoding.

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
- **Why verification has headroom:** Decoding one token reloads Qwen's full weights from GPU memory, leaving arithmetic units mostly idle. In our P-EAGLE pilot ([`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5), target verification took nearly the entire cycle, and both our L40 width sweep ([`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv)) and L4 operator trace ([Section 6.5](#65-profiling)) confirm that checking 32 candidate tokens costs barely more than checking one.
- **Core idea:** Spend those nearly free verification rows on deeper paths where the drafter stays accurate, and on backup branches where the drafter may diverge early—without changing a single output token.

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

The table below pairs serial Qwen against our headline optimized configuration—**Golem** (frozen DSpine, 31 candidate nodes, depth 31) with fused cache writes on the same L40—alongside our mixed-task, Compact, and memory summaries.

| Metric | Baseline | Optimized | Change | Source |
| --- | ---: | ---: | ---: | --- |
| Correct answers (GSM8K dev, 8x2) | 16/16 | 16/16 | None (exact) | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Latency per request (p50, L40) | 5.347 s | 0.481 s | -91.0% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput (GSM8K dev, L40) | 42.73 tok/s | 466.67 tok/s | **10.92x** | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| GPU time per correct answer (L40) | 5.607 s | 0.513 s | -90.8% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Qwen calls after prefill (L40) | 3,818 | 240 | -93.7% | [`l40-14392293.csv`](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Throughput, 30 mixed prompts (A6000, d15) | 41.55 tok/s | 180.06 tok/s | **4.33x** | [`a6000-14373871.csv`](measurements/results/qwen3-draft-reuse/a6000-14373871.csv) |
| Compact `Chain 7` vs. Tree+Branch (A6000) | 115.61 tok/s | 153.38 tok/s | **+32.7%** (`-24.62%` GPU-s; 3.505x AR) | [`Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) |
| Compact early training, updates 2–64 (L40S) | 168.00 s (local DSpine) | 99.57 s (Compact) | -40.73% | [`Team34_HPML_Final_Report.pdf`](deliverables/Team34_HPML_Final_Report.pdf) |
| Peak GPU memory (A100 unseen / concurrent) | — | 18.95 GiB / 21.66 GiB | Fits 40 GB GPU | [`receipt.json`](measurements/results/qwen3-heldout192-a100/receipt.json), [`concurrent-receipt.json`](measurements/results/qwen3-concurrent-a100/concurrent-receipt.json) |
| Model size (BF16 weights) | Qwen3-8B (~16.4 GB) | +DSpine (2.5 GB) / +Compact (~137 MB) | +15.2% / +0.8% | Hugging Face / 68.25M params |

**Measurement protocol:** Every prompt runs twice after GPU warmup, reversing prompt and method order on the second pass to remove drift. Timings synchronize on CUDA completion and cover prefill, drafting, verification, and cache updates while excluding model loading and tokenization.

**Main takeaway:** Golem accelerates Qwen3-8B by an order of magnitude on L40 math without changing a single output token, and its depth-vs-branching split holds cleanly across unseen math, code, and chat prompts on A100.

### Unseen Prompts on A100

To test out-of-sample generalization, we evaluate the full five-arm Shapley factorial (`AR`, `Chain 15`, `Chain 31`, `Tree 15`, `Tree 31`) on unseen official prompts on one A100. Every speculative attempt matches serial Qwen token for token with zero repeat drift. Because absolute token rates vary across GPU families, compare within-GPU speedups rather than raw throughput across cards. Full tables and confidence intervals live in [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/) (preliminary check: [`measurements/results/qwen3-heldout-a100/`](measurements/results/qwen3-heldout-a100/)).

| Unseen benchmark (A100) | Serial Qwen | Best DSpine arm | Speedup (95% CI) | Exact | Quality (unchanged) | Shapley Depth / Branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K test (96x2) | 75.62 tok/s | `Tree 31`: 584.80 tok/s | **7.73x** (7.33x–8.15x) | 192/192 | 164/192 (85.4%) | **48.7% / 51.3%** |
| HumanEval (48x2) | 72.90 tok/s | `Tree 31`: 342.63 tok/s | **4.70x** (4.28x–5.17x) | 96/96 | 48/96 raw / 78/96 ext. | **18.6% / 81.4%** |
| MT-Bench (48x2) | 75.73 tok/s | `Tree 15`: 246.96 tok/s | **3.26x** (3.09x–3.47x) | 96/96 | unjudged | **-15.9% / 115.9%** |

### Concurrent Serving on A100

To test how batching affects the chain-vs-tree trade-off on higher-bandwidth hardware, we compare `Qwen AR`, `Chain 15`, `Chain 31`, and `Tree 31` on unseen GSM8K test questions under single, grouped four-slot, and continuous-refill burst arrivals on one A100. Every attempt matches serial Qwen token for token with identical accuracy. Full latency breakdowns live in [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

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
└── deliverables/                    # Team34_HPML_Final_Report.pdf, Golem-Compact.tex, Team34_HPML_Final_Presentation.pptx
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
- **Run tags:** Setup, correctness checks, and drafter training runs live in this project ([`baselines/tracking.md`](baselines/tracking.md)). The project owner manages `baseline`/`optimized` tags and saved views inside W&B.
- **Inference CSVs:** Paired baseline-vs-optimized inference measurements live under [`measurements/results/qwen3-draft-reuse/`](measurements/results/qwen3-draft-reuse/), [`measurements/results/qwen3-heldout192-a100/`](measurements/results/qwen3-heldout192-a100/), and [`measurements/results/qwen3-concurrent-a100/`](measurements/results/qwen3-concurrent-a100/).

---

## 8. Correctness and Trade-Offs

**Exact-output guarantee:** Every speculative response is checked token for token against greedy serial Qwen on the same GPU with zero tolerance. Across every controlled Insomnia and Colab A100 run, speculative outputs match serial Qwen identically with unchanged task accuracy and zero repeat drift (minor differences against stock Transformers come solely from BF16 reduction order on near-tied logits).

**What the results tell us:**

- **Spend verification slots where the drafter stays predictable:** On unseen A100 prompts, structured math benefits evenly from deeper horizons and backup branches, code relies primarily on branching, and extending unbranched chains past 15 actually slows every open-ended MT-Bench prose category (figure below).
- **Tree search transfers beyond one pretrained drafter:** Golem boosts mixed-task throughput on both DSpine and DSpark, and speeds up our small trained Compact drafter on RTX A6000 at fixed depth without retraining—with optional branch lookup helping most on repetitive passages.
- **GPU memory bandwidth flips the concurrency winner:** When four requests share one GPU, a 32-row tree asks the target model to verify 128 tokens at once. On RTX A6000, that added per-call cost outweighs the calls saved by branching, so shorter chains edge ahead; on A100, roughly twice the memory bandwidth keeps `Tree 31` ahead across single, grouped, and burst loads (figure below).
- **Overhead and early-training caveats:** Drafter weights add GPU memory footprint, and a tree that saves no calls runs slightly slower than a chain. Early local DSpark and DFlash controls stayed below `1x` because their predictions had not yet converged under too few optimizer updates, not because of verifier overhead.

![Unseen 192-prompt A100 results and Shapley attribution](measurements/results/figures/heldout192_a100_shapley.png)

![Concurrent A100 throughput across C=1, 6x4, and 1x24](measurements/results/figures/concurrent_a100_throughput.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Claude Code) | Explained code, branches, and reports to a team member | None | *(to be confirmed by team member)* |
| Claude (Claude Code) | Drafted the initial `README.md` from reports, code, and CSV files | `README.md`, all sections except contribution statements | *(to be confirmed by team member)* |
| Google Antigravity (Gemini) | Helped write and debug Colab A100 scripts, unit tests, LaTeX edits, slide figures, and prose revisions | `colab_heldout_eval.py`, `colab_concurrent_eval.py`, `test_colab_heldout.py`, `Golem-Compact.tex`, `Team34_HPML_Final_Presentation.pptx`, `README.md` | Unit tests, HumanEval grader control, exact-match audits, CSV recomputation, clean TeX build, link checks, and visual QA |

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
