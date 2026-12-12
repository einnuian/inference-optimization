# Qwen3-8B development measurements

Each CSV contains the timing and verification counts for one GPU allocation. The rows preserve prompt pairing within the file. The export omits prompt text, token IDs and device identifiers.

| File | Experiment | Commit | Timing records | SHA-256 of the full timing file on the cluster |
| --- | --- | --- | ---: | --- |
| [a6000-14370654.csv](a6000-14370654.csv) | Same-card pilot | `6905069` | 240 | `30749ff7db4ce0a2a43bfd3444e8606b3423ac9bfa400cfd746cb9a2e883869a` |
| [a6000-14370714.csv](a6000-14370714.csv) | New compact model at update 256, uniform weighting | `adcd651` | 80 | `11bbaf5738312b4e755adcbf6a1aed7976de838fca71715967392936bdbaf589` |

## Main result

On the shared RTX A6000, fresh DSpark delivered 112.11 tokens per second. The two-check reuse policy delivered 112.47. All 20 pairs matched each other, and both approaches matched ordinary greedy Qwen on 10 of 20 pairs. Resampling ten prompts with repeats together gives a 95% interval of 0.990 to 1.014 for the rate ratio. The sample supports a tie. The rule skipped eight drafter calls in 442 verification steps.

The first compact model reached 35.83 tokens per second against 30.89 for Qwen on its training card. Ten of 20 outputs matched serial Qwen exactly. This checkpoint needs an independent comparison against released weights on a common device.

## Columns

- `prompt` numbers the ten exposed prompts by their first appearance in the serial reference. `repeat` starts at zero. Pair on both columns.
- `seconds` covers prompt processing through returned token IDs with GPU synchronization. Sum `output_tokens` and divide by summed seconds. The reciprocal times 1,000 gives GPU-seconds per thousand output tokens on the allocated card.
- `verifier_steps` excludes prefill. Subtract the first token per request before computing tokens per verification. `accepted` excludes bonus and correction tokens.
- `skipped_drafter_passes` counts reused suffixes. `reused_first_hits` counts those with at least one accepted guess. `full_seven` counts seven-position rounds where all guesses matched.
- `native_same`, `serial_same` and `block_same` indicate exact output matches to Transformers, the run's serial reference and the eight-row dummy control. In both files the first two references coincide. An empty block field means that the allocation lacked the dummy control. `native_first_difference` uses zero-based positions and stays empty for a match.

See the [experiment protocol](../../../training/reuse/README.md) for the models, limitations and regeneration commands.
