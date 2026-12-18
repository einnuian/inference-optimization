# HPML Final Project: Inference Optimization Through Multi-Token Prediction with Speculative Decoding

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 34
- **Members:**
  - Ayo Adetayo (aa5886, GitHub: [@ayo-aa](https://github.com/ayo-aa)): controlled decoder, tree search, Compact training, cluster workflows and measurements
  - Anh Nguyen (ahn2130, GitHub: [@einnuian](https://github.com/einnuian)): Insomnia & GCP setup, P-EAGLE feed-forward notebook, Qwen3-8B pilot run
  - Pilar Maldonado (pim2109, GitHub: [@pm804](https://github.com/pm804)): single-GPU depth/width evaluation harness, T4 drafter cost benchmark
  - Quang Nguyen (qnn2102, GitHub: [@Quang-N-Nguyen](https://github.com/Quang-N-Nguyen)): P-EAGLE notebook with extended validation

### Contribution Statements

- **Ayo Adetayo:**
- **Anh Nguyen:** I set up the initial environment on GCP and Insomnia, and ran EAGLE on our own set up. I was responsible for the Qwen3-8B pilot run. I also prepared the README and presentation slides for the project.
- **Pilar Maldonado:**
- **Quang Nguyen:**

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/einnuian/inference-optimization |
| Experiment-tracking dashboard (public) | https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines |
| Final report | **[TODO: add file]** |
| Final presentation | [Team34_HPML_Final_Presentation.pptx](deliverables/Team34_HPML_Final_Presentation.pptx) |

---

## 1. Problem Statement

We optimize single-request **inference** for Qwen3-8B. Ordinary decoding runs the full 8B model once for every output token. Speculative decoding lets a small drafter propose several tokens that Qwen checks in one pass. We aim to reduce the number of Qwen calls, and the cost of each call, without changing the output.

---

## 2. Model and Setup

- **Model:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (frozen, Apache-2.0). The main drafter is Tencent's released [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16). We also test released DSpark, DFlash and xPress, and train our own 68M-parameter drafter, **Compact**.
- **Framework:** PyTorch 2.9.1, Transformers 5.10.2, Triton 3.5.1
- **Dataset:**
  - Headline evaluation: 8 development questions from the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) training split (MIT).
  - Mixed evaluation: 30 prompts, 3 from each of 10 benchmarks ([manifest](benchmarks/manifest.json)).
  - Compact training: 18,618 Qwen3-8B replies to [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) prompts (Apache-2.0).
- **Changes from the upstream implementation:** our own Qwen decoder and verifier, tree search over drafter proposals, DSpine drafts extended from 15 to 23 and 31 positions without retraining, a fused attention-cache write kernel, and Compact.
- **Hardware:** Columbia Insomnia cluster, one GPU per run (NVIDIA L40, L40S or RTX A6000), CUDA 12.6

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** *serial Qwen*, which generates one token per call in our decoder: **42.73 tokens/s** on one L40 (batch size 1, greedy decoding).
- **Bottleneck:** memory bandwidth, paid once per sequential Qwen call. The baseline makes 3,818 calls after prefill to return 3,834 tokens. The evidence is stage-level timing, supported by an operator trace of single Qwen calls on an L4 ([Section 6.5](#65-profiling)):
  - **Qwen dominates the cycle.** In our Qwen3-8B pilot (P-EAGLE drafter, L40S), checking drafts with Qwen took 30.30 of 35.10 ms per cycle (86%). Drafting took 4.29 ms (12%) and other work 0.51 ms (1%). Source: [notebook](peagle_ffn.ipynb), Step 5.
  - **Extra tokens per call are nearly free.** One Qwen call took 23.30 ms for 1 token, 24.25 ms for 16 and 25.00 ms for 32 (L40). If compute were the limit, time would grow with the token count. Source: [job 14389766](measurements/results/qwen3-draft-reuse/l40-14389766.csv), fused cache writes.
  - **The operator trace shows the same pattern.** On an L4, a 32-token call took 4.6% more GPU time than a 1-token call, and matrix multiplies took 98.2% of kernel time. The trace has one sample per width and does not measure bandwidth directly.
  - **Implication:** confirm more tokens per call. The pilot confirmed only 1.36 per cycle and ran 1.03× as fast as standard decoding.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Checking several tokens per call removes most calls | DSpine chain of 15 | Not recorded | 8.18× throughput over the baseline (L40) |
| Alternative tokens recover from an early wrong guess | Tree of 31 candidates, depth 15 | Not recorded | 10.96% less GPU time than the chain (L40) |
| Many drafts are fully accepted, so longer paths save calls | Depth 15 → 23, same 31 candidates | 17.81% fewer calls (CPU replay) | 16.44% fewer calls, 14.61% less GPU time (L40) |
| Separate normalize, rotate and store steps add cost to every call | Fused cache writes | Not recorded | 2.66% less GPU time (L40, tree with halved scores) |
| A smaller drafter trained from scratch can also cut calls | Compact with a 15-candidate tree | Not recorded | 1.82× throughput over serial Qwen (A6000) |

---

## 4. Results Summary

Baseline is serial Qwen. Optimized is DSpine with 31 candidates and depth 31. Both use fused cache writes on the same L40.

| Metric | Baseline | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Correct answers (GSM8K) | 16/16 | 16/16 | None | [job 14392293](measurements/results/qwen3-draft-reuse/l40-14392293.csv) |
| Latency per request (p50) | 5.347 s | 0.481 s | −91.0% | same file |
| Throughput | 42.73 tok/s | 466.67 tok/s | **10.92×** | same file |
| GPU time per correct answer | 5.607 s | 0.513 s | −90.8% | same file |
| Qwen calls after prefill | 3,818 | 240 | −93.7% | same file |
| Throughput, 30 mixed prompts (A6000, depth 15) | 41.55 tok/s | 180.06 tok/s | **4.33×** | [job 14373871](measurements/results/qwen3-draft-reuse/a6000-14373871.csv) |

**Measurement method:** two runs per prompt, with prompt and method order reversed in the second. Each method is warmed up first, and timing ends after the GPU finishes. Times include prefill and drafting but exclude model loading and tokenization.

**Headline result:** Tree-based speculative decoding with longer DSpine drafts raised Qwen3-8B throughput from 42.73 to 466.67 tokens/s (10.92×) on one L40, with identical output tokens on eight GSM8K development questions.

---

## 5. Repository Structure

```
.
├── README.md
├── training/
│   ├── reuse/              # decoders, tree search, Compact, benchmarks, Slurm scripts
│   ├── cluster/            # data, checkpoint and runtime setup jobs
│   └── *.py                # corpus preparation and the earlier reserve-state drafter
├── measurements/
│   ├── results/            # per-request CSVs and analysis
│   └── report/             # midpoint report and slides
├── benchmarks/             # evaluation prompts, sources and licenses
├── baselines/              # serving-engine setup (SGLang, vLLM)
├── tests/                  # unit and parity tests
├── tools/                  # job-definition builders
├── peagle_ffn.ipynb        # P-EAGLE feed-forward pilot
├── peagle_ffn_t4_cost_bench.ipynb  # drafter cost by feed-forward width (T4)
├── requirements.txt        # pinned versions used for the reported results
├── LICENSE                 # [TODO: add]
└── deliverables/           # final presentation; final report [TODO: add file]
```

`training/reuse/` holds the code, configurations and scripts that the course template places in `src/`, `configs/` and `scripts/`.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/einnuian/inference-optimization.git
cd inference-optimization
# Pass absolute paths. Installs pinned PyTorch, Transformers and drafter sources.
bash training/setup_baseline_runtime.sh "$HPML_TRAIN_ROOT" "$(command -v python3.12)"
```

**Requirements:** Python 3.11 or 3.12, CUDA 12.6, Slurm, and one L40, L40S or A6000 (48 GB each).

The GPU scripts target Insomnia. First follow the [cluster setup](baselines/insomnia.md), then [stage a release](training/reuse/README.md#run-and-verify). Run the commands in 6.2 to 6.4 from that release directory.

### 6.2 Data

```bash
sbatch training/reuse/peers.sbatch    # DSpine and xPress checkpoints
```

Datasets and checkpoints are not committed. `training/cluster/acquire_teacher.sbatch` and `acquire_released.sbatch` fetch Qwen3-8B and the other drafters. `training/reuse/math_panel.sbatch` builds the frozen GSM8K panel.

### 6.3 Baseline and Optimized Runs

One job measures the baseline and every DSpine depth on the same GPU. Set `study` as in the release instructions and `panel` to the directory containing `panel.json`.

```bash
sbatch --gres=gpu:l40:1 --output="$study/logs/%x-%j.log" \
    training/reuse/native.sbatch depth 8 "$panel"
```

The reported run used revision `81b3732`.

### 6.4 Evaluation

The job scores its own answers. Compare `gpu_s_per_correct` and `tokens_s` in `totals.csv`. To export per-request results:

```bash
python3 -m training.reuse.export_attempts --root "$HPML_TRAIN_ROOT" \
    --study "$panel" --folder "$folder" --out attempts.csv
```

### 6.5 Profiling

We used stage-level timing with GPU synchronization for the reported results. We also recorded one operator-level trace of the Qwen call on an L4.

| Measurement | Where | How to rerun |
| --- | --- | --- |
| Draft, check and other time per cycle (L40S, 4 MT-Bench prompts) | [`peagle_ffn.ipynb`](peagle_ffn.ipynb), Step 5 | Run the notebook with `PILOT = True` ([setup](SETUP_NOTEBOOK.md)) |
| Time per Qwen call at 1, 16 and 32 tokens (L40) | [`l40-14389766.csv`](measurements/results/qwen3-draft-reuse/l40-14389766.csv) | `sbatch --gres=gpu:l40:1 training/reuse/verify_latency.sbatch` |
| Time and Qwen calls per request | [result CSVs](measurements/results/qwen3-draft-reuse/) | See 6.3 |
| Drafter cost at 100%, 75% and 50% feed-forward width (T4) | [`peagle_ffn_t4_cost_bench.ipynb`](peagle_ffn_t4_cost_bench.ipynb) | Run all cells on a T4 |

**Operator trace (NVIDIA L4, 23 GB).** One Qwen3-8B call per width, after three warmup calls per width. Files: [operator summary](measurements/results/qwen3-l4-trace/profile.txt) and [full trace](measurements/results/qwen3-l4-trace/trace.json).

| Tokens per call | GPU time | Change from 1 token | Kernels running | Gaps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 ms | | 66.1 ms (97.4%) | 1.7 ms |
| 16 | 69.3 ms | +2.1% | 67.7 ms (97.8%) | 1.6 ms |
| 32 | 71.0 ms | +4.6% | 69.4 ms (97.8%) | 1.6 ms |

The matrix-multiply kernel `_dot` takes 199.5 ms of the 203.2 ms total kernel time (98.2%). No other kernel exceeds 0.5%. The small increase with width is consistent with the memory-bandwidth bottleneck, but the trace does not measure bandwidth directly. Gaps between kernels take under 3% of each call, so launch delays are not the limit within a call.

The trace has one sample per width and runs without CUDA graphs, which adds launch overhead. Do not compare these times with the L40 results.

To record the trace, run the script below on a GPU node. `--out` must be a new directory. Open the new `trace.json`, or the recorded one linked above, in https://ui.perfetto.dev.

```bash
python -m training.reuse.profile_qwen --root "$HPML_TRAIN_ROOT" --out "$HOME/qwen-profile"
```

**Drafter cost (Tesla T4).** Halving the P-EAGLE drafter's feed-forward width removes 39% of its weights but only 7% to 20% of its time per step. This benchmark uses random weights and Llama-3.1-8B layer sizes, so it measures cost, not acceptance or speedup.

### 6.6 Quickstart: Headline Result

This recomputes the headline from the recorded measurements in seconds, without a GPU. To measure it again, use 6.3.

```bash
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open("measurements/results/qwen3-draft-reuse/l40-14392293.csv")))
def total(method):
    r = [x for x in rows if x["method"] == method]
    return sum(float(x["seconds"]) for x in r), sum(int(x["output_tokens"]) for x in r)
bs, bt = total("target/serial")
fs, ft = total("dspine/graph-tree-best31-d31-first31-flex-shared")
print(f"baseline {bt/bs:.2f} tok/s, optimized {ft/fs:.2f} tok/s, speedup {bs/fs:.2f}x")
PY
# baseline 42.73 tok/s, optimized 466.67 tok/s, speedup 10.92x
```

**Checkpoints:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [DSpine](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16). **[TODO: link Compact weights if released]**

---

## 7. Experiment Tracking

- **Dashboard:** https://wandb.ai/ayoadetayo-columbia-university/hpml-pretrained-baselines
- **Platform:** Weights & Biases
- **Run tags:** **[TODO: no runs are tagged yet; add `baseline` and `optimized`]**
- **Report or saved view:** **[TODO: add a baseline vs. optimized view]**

The dashboard holds drafter training and setup runs. The speed results in Section 4 are stored as [CSV files](measurements/results/qwen3-draft-reuse/). **[TODO: log them to the dashboard]**

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** we compared every output token with serial Qwen, with zero tolerance. All 192 attempts in the L40 job matched and were graded correct. On the 30 mixed prompts, DSpine and DSpark also matched serial Qwen on every attempt. They matched standard Transformers on 44 of 60, because a different floating-point order can change near-tied tokens.

**Observations:**

- **Longer drafts:** depth 23 used 14.61% less GPU time than depth 15 (95% interval 11.67% to 17.30%), because more tokens were accepted per call. Depth 31 added only 1.45%, and that interval includes zero.
- **Branching:** on mixed prompts, a 31-candidate tree saved 12.08% of GPU time for DSpine and 8.75% for DSpark, because it removed Qwen calls.
- **Trade-offs:** the drafter adds a 2.5 GB checkpoint, and each extra candidate adds work to every call. A tree that saves no calls is slightly slower: one L40S question took 2.29% longer.
- **What did not work:** our local DSpark and DFlash models, trained for only 72 updates, ran slower than serial Qwen (31.82 and 33.11 vs. 41.06 tok/s on an L40). The authors' code gave nearly the same acceptance, which points to the trained weights rather than our decoder.
- **Limits:** the headline uses eight development questions, batch size 1 and our own decoder as baseline. It is not a comparison with a production engine such as SGLang or vLLM.

**[TODO: add 1 or 2 figures]**

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Claude Code) | Explained the codebase, branches and reports to a team member | None | [TODO] |
| Claude (Claude Code) | Drafted this README from our reports, code and result files | `README.md`, all sections except the contribution statements | [TODO] |
| [TODO: every other AI tool used by any member] | [TODO] | [TODO] | [TODO] |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

**[TODO: choose a license and add `LICENSE`. The course recommends MIT, Apache-2.0 or BSD.]**

```bibtex
@misc{team342026hpml,
  title  = {Inference Optimization Through Multi-Token Prediction with Speculative Decoding},
  author = {Adetayo, Ayo and Nguyen, Anh and Maldonado, Pilar and Nguyen, Quang},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/einnuian/inference-optimization}
}
```

**Contact:** open a GitHub Issue.
