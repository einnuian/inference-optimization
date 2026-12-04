# Complete-response benchmark for Experiment 2

Run the benchmark on one allocated BF16-capable CUDA GPU with the Torch and Transformers versions recorded in the trained checkpoint. The command pairs ordinary cached Qwen3-8B decoding with ReserveB decoding on the same target, GPU and tokenized messages. Each request starts with an empty target cache. The default panel contains the 32 previously exposed development prompts from `released_dev32.json`.

```sh
python -m training.measure_reserve_responses \
    --teacher-snapshot "$TEACHER_SNAPSHOT" \
    --checkpoint "$RESERVE_CHECKPOINT" \
    --out "$NEW_RESULT_DIRECTORY" \
    --decode greedy stochastic \
    --max-new-tokens 2048 --repeats 2 --profile-rounds
```

Supply a trained candidate or an optimizer checkpoint that contains its model state, signed configuration, target revision and positive update count. The program loads both models with BF16 weights. The training runtime, drafter source, branch adapter and verifier must match the checkpoint signature. Use `--panel` to supply a JSON object with a `rows` array or a JSONL file. Each row needs a unique string `id` and a `messages` array. The tokenizer applies the frozen Qwen non-thinking template once for both arms. The program checks that each prompt and its entire output cap fit the common context window.

The greedy law uses the target argmax. Both stochastic arms sample the full vocabulary at the checkpoint's target temperature, which you can set with `--temperature`. The ordinary arm uses serial target logits. The reserve arm targets its parallel verifier's logits. BF16 computation can give the two paths different conditional probabilities at the same prefix. The draft uses its trained unit-temperature proposal law. Verification uses each sampled draft token's conditional proposal distribution, the target acceptance probability, residual correction after rejection and a target bonus after full acceptance. EOS IDs count toward the committed length. Greedy runs compare every emitted ID and record the first divergence in each mismatched request. Stochastic runs report each arm's sampled IDs. Their random draws follow different sequences.

ReserveB preserves committed Qwen KV across rounds. After the fourth verification, the next refresh starts from the last committed anchor and the target features at its predecessor. Each nonterminal commit crops speculative KV beyond that predecessor. The recurrent rounds receive the preceding bank and branch feedback.

## Read the measurements

The primary throughput divides total committed tokens by total synchronized request seconds. GPU-seconds per 1,000 committed tokens divides total request GPU-seconds by total committed tokens and multiplies by 1,000. Both arms use exactly one GPU. These measures cover warmed generation from tokenized prompt to output IDs. Model loading, tokenization, warmup, diagnostics and output serialization take place outside the timed requests. The two models stay resident throughout the paired comparison. Arm order alternates across prompts and repetitions.

The ordinary decoder prefills the full prompt and projects the final hidden state to obtain the first next-token logits. ReserveB prefills through the token immediately before the final prompt token and processes that final anchor in its first verification. Each arm records its native prefill interval, the remaining decode interval and their combined request time. Use combined request time when comparing complete responses.

- `run.json` records model and input identities, runtime, device, sampling settings and warmup IDs.
- `responses.jsonl` records prompt and completion IDs, stopping reason, synchronized durations and committed token rates. Each ReserveB round records bank rows, submitted proposals, reached proposals, accepted proposals, corrections, bonuses and committed tokens.
- `summary.json` reports token-weighted rates, GPU-seconds, paired greedy mismatches and round totals. A greedy mismatch gives the command a failing exit status.
- `conditional-drift.json` records an untimed comparison at matching prefixes. The probe starts at the prompt endpoint and at an ordinary Qwen completion prefix for each of the first two prompts. Each probe compares serial target logits with branch-verification logits and reports argmax changes, total variation distance between token distributions and maximum absolute logit difference.
- With `--profile-rounds`, `round-profile.jsonl` records a separate replay of the first repetition after every timed request finishes. The program verifies replayed IDs against the timed response. Draft time includes the bank update and proposal head. Verification time includes the frozen target branch and acceptance sampling. State time includes recording the decision, cropping the cache and preparing the next round. The request interval also covers final cache cleanup.

## Compare released and newly trained baselines

The released greedy EAGLE-3, P-EAGLE, DFlash and D-Spark comparisons use the existing producer runtimes in `training.released_development`. Their controller, parity qualification and output conventions appear in `training/released-development.md`. For cross-method comparisons, align the panel digest, tokenizer and target revision, EOS policy, output cap and full-request timing. Each released method has its own ordinary-target measurement in its native backend, including the vLLM reference for P-EAGLE.

For newly trained EAGLE-3, DFlash and D-Spark checkpoints, `training.export_native` exports a selected candidate. Each planned adapter connects those weights to the matching DeepSpec evaluator. The P-EAGLE export requires its compatible serving runtime. Each integration needs full-response greedy token parity against its backend's ordinary Qwen, followed by qualification of its sampling law before reporting stochastic throughput. The command above measures ReserveB and ordinary Qwen.

## Register inactive cluster measurements

After committing the benchmark, render candidate descriptors against that exact release. Pass each reviewed or candidate predecessor descriptor to the builder. The cluster interpreter for Experiment 2 lives under `$HPML_TRAIN_ROOT/../envs/team-peagle-cu124-py310/bin/python`.

```sh
python tools/build_reserve_response_units.py \
    --checkout "$CHECKOUT" --revision "$RELEASE_COMMIT" \
    --training-root "$HPML_TRAIN_ROOT" --output "$INACTIVE_DESCRIPTOR_DIRECTORY" \
    --producer-descriptor "$RESTART_B_DESCRIPTOR" \
    --producer-descriptor "$PILOT_A8_DESCRIPTOR" \
    --producer-descriptor "$PILOT_A32_DESCRIPTOR" \
    --producer-descriptor "$PILOT_A128_DESCRIPTOR"
```

Each supplied pilot creates two independent candidate units. Each unit runs two repetitions of one law over the registered 32-prompt panel with the 2,048-token cap. The stochastic unit waits for its matching greedy unit to pass. Each unit needs at least two hours left in the allocation when it starts. The two-hour admission floor is an initial scheduling setting. Qualification and pilot measurements provide the first observed runtimes.

The pilot unit uses the terminal optimizer checkpoint at `study-v1/10k/<arm>-s42/checkpoint.pt`. Its training-complete receipt identifies the optimizer update, exact checkpoint digest, target revision and producer commit. The optional qualification unit runs both laws on the two existing qualification prompts with a 32-token cap. Its input is `qualification/training-v2/short-b/checkpoint.pt`, whose two updates the restart receipt verifies. The qualification receipt identifies this evidence separately from every 10K pilot.

Completed results live under `measurements/reserve-responses/<release>/<arm>/<law>/`. The worker publishes the complete directory after it checks the input identities, coverage, greedy parity and output hashes. When a worker stops during measurement, the next attempt restarts that law with a clean process. A failed or interrupted attempt preserves its diagnostic files in the results parent directory.
