# Test a shared vocabulary projection in Compact

**The study measures whether Compact finishes four requests faster when it scores all active requests in one matrix multiplication.** Each request keeps its own prefix, attention cache and tree search. The two Compact methods share the frozen step-4,608 checkpoint and the full Qwen3-8B vocabulary.

| Method | Decoding step |
| --- | --- |
| Serial Qwen | Qwen produces the greedy reference tokens that every method must match. |
| Original Compact | Each active request scores seven positions against 151,936 tokens in a separate call. |
| Grouped Compact | One call scores seven positions per active request. Each request receives its own seven rows of scores. |

When all four requests remain active, the grouped head scores 28 rows in one call. Both Compact methods score 4,254,208 values across those requests. Each request builds a 31-node tree from its scores, and Qwen verifies the tree with the same 32-row layout. When one request remains, the grouped method uses the original single-request graph. Its timing includes the Python checks that dispatch the active requests.

Before timing starts, the study checks all 15 nonempty subsets of the four requests. The checks compare captured GPU execution with direct execution and verify that each request retains its own inputs. Changes in matrix shape can affect BF16 rounding, so the audit counts changes in proposed trees and accepted advances at concurrency four. The audit requires identical single-request paths for both Compact methods and identical visible tokens across all methods and repeats.

## Prepare a private release

1. Set `private` to your private verification directory and `REUSE_COMMIT` to the full 40-character commit hash. Use a staged copy of `training`, `tests` and `tools` under `$private/source/$REUSE_COMMIT` with its `release.sha256` manifest. Ensure that `$private/logs` exists before submission. Keep the logs and run directories private because the study records token IDs.
2. Use absolute paths so that each input resolves from the staged release. Set `root` to the existing training root and `panel` to the screened GSM8K development directory containing `panel.json`. Set `match` to the original Compact directory containing `trained.json` and `fixed-4608.pt`.
3. Check that the root contains the pinned Qwen snapshot receipt, the local environment and the original study inputs. The loader checks the training references against `study-local-round1/dspark-s42/training-complete.json` and `study-local-round1/dflash-s42/training-complete.json`. Because the study uses the shared `dspine-depth` panel profile, registration also verifies the DSpine source, receipt and weights under the paths recorded by `research-reuse-dec12/peers`. Only the three methods above enter the timing schedule.

## Run and verify the development comparison

1. From the staged release, submit the four-question pilot on one A6000, L40 or L40S. The launcher checks the release, runs CPU tests and copies the verified Qwen snapshot into private job scratch. The pilot uses panel indices 0 through 3.

```bash
umask 077
mkdir -p "$private/logs"
cd "$private/source/$REUSE_COMMIT"
export HPML_TRAIN_ROOT="$root" HPML_VERIFIED_ROOT="$private"
run=training/reuse/compact_group_study.sbatch
log="$private/logs/%x-%j.log"
sbatch --parsable --output="$log" "$run" 4 "$panel" "$match"
```

2. After the pilot prints `VERIFIED`, set `pilot` to the output directory that the log identifies under `$private/runs/$REUSE_COMMIT`. Submit the six development quartets at indices 8 through 31. The study reconstructs the pilot from the same release and records the hash of its completion receipt before the follow-up begins.

```bash
sbatch --parsable --output="$log" "$run" 24 "$panel" "$match" "$pilot"
```

3. After the follow-up prints `VERIFIED`, set `result` to its output directory and `gpu` to its GPU label. From the same release, reconstruct the comparison using the saved timings and token paths. To check the pilot alone, use its output directory and GPU label, set `--count 4` and omit `--pilot`.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.compact_group_study verify \
  --root "$root" --study "$panel" --match "$match" --gpu "$gpu" \
  --out "$result" --count 24 --pilot "$pilot"
```

## Interpret the results

1. In `checks.json`, find the original-to-grouped comparison at concurrency four under `results.comparisons`. A positive `saved_pct` means that grouping reduced elapsed time. Compare each Compact method with serial Qwen separately to see whether drafting improved end-to-end performance.
2. In `results.totals`, compare `gpu_s_correct` and `tokens_s` at each concurrency. Two timed passes run the schedule in opposite orders. Each group contributes its elapsed time once, including prompt processing and incorrect answers. The scorer reports a null cost per correct answer when every answer is wrong.
3. In `results.stats.measured`, compare `draft_head_calls` and `draft_scores`. The study derives these counts from the verified steps and the projection rule for each method. Both counts describe the base vocabulary projection. The separate transition corrections still run for each request and contribute to elapsed time. If proposal changes affect the number of decoding steps, inspect `results.stats.changes` alongside the separate replay clocks in `results.components`. The replay clocks overlap, so interpret each clock independently.
4. For the 24-question study, read `low` and `high` as the endpoints of a 95% bootstrap interval for elapsed savings. At concurrency four, the analysis resamples six whole quartets and keeps both passes together. The pilot supplies one quartet, so use it to check correctness and execution. Both stages use development data and leave all 192 held-out questions untouched.
