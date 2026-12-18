# Local DSpine training and four-model comparisons

## Complete the existing H100 PCIe comparison

The existing comparison contains trained Compact, DSpark and DeepSpec DFlash-7 checkpoints. The H100 job adds local DSpine alone. It starts from fresh draft weights and freezes Qwen3-8B. DSpine proposes seven future tokens from one confirmed token. The job uses the same two reply permutations as all three prior runs. It matches Compact's original batch size, learning rate, start positions and end masks. A block may use the final prompt token to predict the first assistant token. The separate four-model protocol below restricts starts to the assistant reply.

The trainer checks the saved Compact receipt from job `14456254`, reconstructs the hash of all prediction starts and verifies each group of eight replies. The expected totals are 36,864 presentations, 57,695,503 input tokens, 2,334,477 starts and 16,211,186 labels. The original DSpark and DeepSpec DFlash-7 runs used a different number of supervised positions and optimizer updates. The comparison measures each complete training procedure.

1. On Insomnia, create a private release directory named after the full commit and stage the committed `training` directory. From the release directory, run the following commands once for the missing DSpine checkpoint.

```bash
set -euo pipefail
umask 077
root=/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203
work=$HOME/hpml-data/verification-20261216
plan=$work/update-schedule/2b42a7acb501e8eaca7d81a518340d924deaff6f/14456254-0/inputs.json
dest=$root/research-reuse-dec12/spine-round1
mkdir -p "$dest" "$work/logs"
find training -type f -print0 | sort -z | xargs -0 sha256sum > release.sha256
sbatch --output="$work/logs/%x-%j.log" training/reuse/spine_round1.sbatch "$plan" "$dest"
```

2. Check the device name and UUID in the first event. Slurm requests one H100 on `ins048`. The trainer requires an H100 PCIe. The scheduler can assign either physical card on that node. The run records the assigned device on each restart.
3. Check training loss, gradient norms, agreement with greedy Qwen, consecutive matches and distinct proposals. The first 64 updates form part of the full training run. The trainer saves evaluation weights at updates 64, 256, 1,152, 2,304, 3,456 and 4,608. It also rotates a restart checkpoint containing FP32 weights, AdamW state, the frozen transfer codes and training progress. A time warning triggers requeue after additional training progress.
4. Before comparing speed, check `trained.json` and the prediction counts. Pair the fixed final checkpoint with the existing three checkpoints and serial Qwen. Evaluate seven-token chains on the same physical GPU with identical prompts, generation settings and stopping rules.

## Experiment A across short allocations

The [training job](experiment_a.sbatch) requests one A6000, L40 or L40S, eight CPUs and 48 GiB of host memory for 35 minutes to three hours. The first allocation fixes the GPU model for all four drafters. The trainer records each physical GPU identifier and job ID. Report any changes of card when interpreting the timings.

The [trainer](experiment_a.py) starts local DSpine first, followed by DSpark, DeepSpec DFlash-7 and Compact. Each model starts from fresh weights and keeps its own objective. The first 64 updates cover the same 512 replies for each method. After the first optimizer update, the trainer tests the longest context, records peak GPU memory use and discards both diagnostic gradients. After 64 updates, the trainer saves the optimizer to disk. When shared storage runs low, the trainer can defer a model’s first 64 updates until its turn in the full training sequence. Each method receives 4,608 updates in total.

Slurm sends a warning seven minutes before the allocation ends. The trainer saves progress after the current update. The first allocation submits one continuation on the chosen GPU model after saving progress. Later time warnings requeue that continuation. If Slurm preempts the first job and assigns a different GPU model, the job requests the original model before training resumes. Each attempt uses the first job’s output folder. An attempt that makes no progress stops for inspection.

1. From a private staged release containing the committed training directory and its checksum file, submit the job once.

```bash
set -euo pipefail
umask 077
work=$HOME/hpml-data/verification-20261216
dest=/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203/research-reuse-dec12/experiment-a
mkdir -p "$dest" "$work/logs"
sbatch --output="$work/logs/%x-%j.log" training/reuse/experiment_a.sbatch "$dest"
```

2. Check the ordered hashes of the actual starts and labels at updates 64 and 4,608. The program compares each eight-reply batch with DSpine and compares the validation prompts and greedy Qwen continuations across methods. A discrepancy stops the comparison. The run retains the same AdamW schedule, gradient clipping, BF16 working weights and FP32 accumulation for all models.
3. Inspect the validation events at updates 0, 8, 32 and 64. The 32-window sample tracks early learning. The 128-window panel tracks longer training. A large loss, low agreement or repeated proposals warrants an investigation into the model and learning schedule. Each valid model still receives the full planned exposure so that a weak early result cannot bias the comparison.
4. After each allocation, inspect the checkpoint and exposure records. The trainer retains six evaluation checkpoints. It saves a rotating optimizer checkpoint at update 64, at intervals of 256 updates when space allows, and on a time warning. A sudden interruption can repeat work since the last save. Include repeated work in total GPU time. If a memory or storage check fails, inspect the recorded diagnostics and test the revised configuration before comparing results.

## Research objective

The experiment asks which training procedure reaches useful inference speedup with the fewest GPU hours. Train Compact, local DSpine, DSpark and DeepSpec DFlash-7 from scratch against the same frozen Qwen3-8B. Each model keeps its own loss, so the result measures the complete training procedure. The read-only data check below works independently of the training jobs. The [DeepSpec adapter](matched_deepspec.py) implements both baseline losses. The [Compact adapter](matched_compact.py) retains the prefix loss.

## Why repeat the comparison

Across [484 shared histories](../../measurements/results/qwen3-draft-reuse/README.md#how-much-the-preceding-context-contributes), local DSpark produced one distinct seven-token block, local DFlash produced 21 and Compact produced 468. On the same study’s 370 histories with all seven labels, DSpark averaged 0.016 consecutive matches, DFlash 0.078 and Compact 3.10. Consecutive matches determine how many draft tokens Qwen can accept.

The [original comparison](README.md#compare-compact-with-the-first-dspark-and-dflash-runs-on-h100) matched the input stream. DSpark and DFlash took 72 updates with [two warmup steps](../../measurements/results/qwen3-draft-reuse/optimizer-schedule.csv). Compact took 4,608 updates with 64 warmup steps. Training also differed in the positions each model predicted. The proposed repeat controls all three differences. A separate experiment that changes one setting at a time would identify which change drives any recovery.

### What the historical checkpoints establish

The original H100 PCIe training logs record 57,695,503 input tokens per model. Summing the training steps gives the figures below. Each hour represents one hour on one GPU during an update. Validation, checkpoint writes, startup and waiting time fall outside this measure.

| Local training run | Updates | Active starts | Scored labels | Training GPU hours | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 4,608 | 2,334,477 | 16,211,186 | 2.304 | 19.28 |
| DSpark | 72 | 15,258,142 | 106,246,070 | 5.398 | 54.99 |
| DeepSpec DFlash-7 | 72 | 15,258,142 | 106,246,070 | 4.801 | 49.74 |

For Compact, sum `seconds` over the 4,608 training records in the two `curve-*.jsonl` files from jobs `14400679` and `14422813`. The start count comes from the [seeded replay](README.md#test-the-effect-of-update-frequency-within-compact). For each baseline, sum `gpu_training_timing[0].training_step_wall_seconds` across the 72 records in `study-local-round1/{dspark,dflash}-s42/optimizer-work.jsonl`. The active start and label totals come from `training_work`.

The old baselines processed 6.55 times as many labels as Compact. Matching the number of replies alone leaves the projection work and number of weight updates unequal. The new comparison fixes the number of scored labels and updates. Each architecture still determines its own projection work. Each baseline also exceeded 48 GiB of peak allocated memory. Each historical microbatch already contained one reply. To fit a development GPU, first share frozen weight storage and process the vocabulary projection in smaller chunks. Verify that the reduced loss and gradients agree with the original computation.

On the 24-question math panel in job `14454824`, the seven-token Compact chain reached 2.642× the serial Qwen rate on one A6000. The paired 95% interval spans 2.492× to 2.796×. DSpark reached 0.773× and DeepSpec DFlash-7 reached 0.819×. All three produced the same 48 outputs as Qwen across two repetitions. The 30-prompt mixed panel still needs the remaining path checks. These rates describe the historical training procedures.

## Verify the exact examples

1. From the repository root on Insomnia, run the following commands in a CPU allocation. The first command checks the corpus and all 72 recorded batch totals per reference. The second computes a checksum for the first 512 presentations, including the actual target token IDs. Set `limit` to `36864` for the full run.

```bash
set -euo pipefail
export HPML_TRAIN_ROOT="/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203"
py="$HPML_TRAIN_ROOT/envs/baselines-torch291-cu126/bin/python"
"$py" -B -m training.reuse.matched_round1 --root "$HPML_TRAIN_ROOT"
"$py" -B - <<'PY'
from contextlib import closing
from pathlib import Path
import os
from training.native_export_contract import TARGET
from training.regenerated_rows import RegeneratedRows
from training.reuse.artifacts import digest
from training.reuse.dspark_updates import order
from training.reuse.overlap import sample_positions

rows = Path(os.environ["HPML_TRAIN_ROOT"]) / "data/local-round1/train.jsonl"
limit = 512
records = []
with closing(RegeneratedRows(rows, split="train", revision=TARGET)) as train:
    for cursor, index in enumerate(order()[:limit]):
        row = train[index]
        answer = row["completion_ids"]
        cuts = sample_positions(len(answer), 64, 42, cursor, "assistant")
        labels = [answer[i:i+7] for i in cuts]
        records.append(dict(tokens=len(row["prompt_ids"]) + len(answer), anchors=len(cuts),
                            labels=sum(map(len, labels)), sha256=digest([cursor, row["id"], cuts, labels])))
print("exposure_sha256", digest([digest(records[i:i+8]) for i in range(0, limit, 8)]))
print({key: sum(r[key] for r in records) for key in ("tokens", "anchors", "labels")})
PY
```

2. Verify that each model uses 18,432 entries from each permutation of all 18,618 replies, with seeds 42 and 43. The full order contains 36,864 presentations, 18,614 distinct replies and 57,695,503 input tokens. Recomputing the epoch boundary from batches of eight would introduce 368 extra presentations.
3. At each zero-based presentation index, select up to 64 shared positions with the [assistant rule](overlap.py). Each position follows a confirmed assistant token and starts up to seven predictions. Mask slots beyond the reply. Compare the checksum above with the positions and labels each trainer actually scores. A mismatch invalidates the comparison.

The independent replay on December 18, 2026 gives the expected counts below. Each starting position can supply up to seven target labels. The end of a reply shortens the last few blocks.

| Stage | Reply presentations | Input tokens | Starts | Scored labels |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 512 | 795,972 | 32,146 | 222,962 |
| Two passes | 36,864 | 57,695,503 | 2,333,614 | 16,205,102 |

The pilot exposure hash is `34c5f7f6e2caf95ce388723c2bdc37d9dd53604b1bbb9f9c1cc5a9acfb01b08d`. The full exposure hash is `f06f5ae091cc2e09b612100ae3bda79c69c49cb7eaed3a657fb7e030dd0d83fa`. Both hashes describe the planned targets. Compare each completed training log against the corresponding hash.

## Prepare the four runs

| Model | Check |
| --- | --- |
| Compact | Apply the assistant rule to the prefix loss. The original sampler also allowed the first assistant token. |
| Local DSpine | Set `slots=8`. For a label at offset `i`, pass `len(prompt_ids) + i - 1` as the confirmed token position. |
| DSpark | Preserve the Markov and confidence heads and the native loss. Feed the shared positions into the block builder. |
| DeepSpec DFlash-7 | Use the [DeepSpec variant](../native_baselines.py) with both extra heads disabled and cross-entropy alone. Keep the authors' released DFlash checkpoint in a separate comparison. |

1. On one non-H100 GPU model, run each method separately with the same software and Qwen revision. Record the GPU identifier and initialization seed. Test the longest reply context and a full set of 64 starts. The historical [native trainer](../train_native.py) requires an H100 and fixes the study anchor count. The new training entry point preserves those historical settings.
2. Run the CPU tests in the pinned environment. Compare the small-model losses and gradients with their reference implementations and reproduce the next update after restoring a checkpoint.
3. For each update, average eight per-reply gradients and clip the combined norm at one. Use BF16 model weights, FP32 master weights and FP32 AdamW states. Accumulate gradients in FP32 where memory permits. Record any precision differences and repeat with a shared precision before attributing a difference to the model.
4. Set AdamW coefficients to 0.9 and 0.95 with weight decay 0.01. Follow the [Compact learning rate](train.py) with an explicit total of 4,608 updates. Increase linearly to 0.0004 at update 64, then decay by cosine to 0.00004 at update 4,608.

## Evaluate the checkpoints

Before training and at updates 8, 32 and 64, evaluate the same [32 fixed histories](matched_eval.py) from the 128 selection replies. Follow Qwen’s greedy continuation until the response ends or seven tokens pass. Measure first-token agreement, mean consecutive matches and distinct proposals. At update 64, also score all 128 histories. Record gradient norms before clipping, mean loss and peak allocated GiB.

The trainer stops if gradients become nonfinite. If predictions collapse to one block, inspect labels and gradients. Compare the first 64 updates with later checkpoints to distinguish slow learning from sustained collapse.

Continue from each saved optimizer state and schedule. Preserve checkpoints at updates 256, 1,152, 2,304, 3,456 and 4,608. Evaluate all 128 selection replies at these checkpoints. Record cumulative GPU hours for training steps and for the full allocation, including validation and checkpointing. Report the first measured checkpoint that reaches each speedup threshold of 2×, 3× and 4× while preserving answer quality. Mark thresholds that remain unreached.

For each timing, pair every seven-token chain with plain Qwen on the same GPU, prompts, decoding settings and stopping rules. Disable lookup and branching. Report completed responses, task accuracy, output agreement, speedup and GPU seconds per correct response. Divide Qwen’s elapsed time by the method’s elapsed time for speedup. Divide total allocated GPU seconds by correct responses for cost. If zero answers are correct, report that count and leave the ratio undefined. Use paired 95% intervals over prompts. Reserve independent test prompts for the final fixed checkpoints. A training advantage requires fewer GPU hours at comparable inference performance and quality.
