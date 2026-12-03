# Released Qwen3-8B development measurements

The panel contains the 30 previously exposed trial prompts and the two earlier Qwen qualification prompts. The trial contributes three prompts each from MT-Bench, Alpaca, Arena-Hard v2, CNN/Daily Mail, GSM8K, MATH-500, AIME25, HumanEval, MBPP and LiveCodeBench. Each entry retains its original benchmark ID, source item ID, message text and text digest. The original trial input file has SHA-256 `b5ae4556936743902d455576aa0d71deb9005ac5f28b8b9a1fd4daa49b20fd1c`. The project’s benchmark source catalogues and license notices apply to these rows. The two qualification prompts retain their qualification labels. The final evaluation should exclude these 32 exposed messages by source ID and text digest. A 128-prompt expansion requires its own frozen development manifest.

## Execution

1. Deploy the modules and panel under the paths in `control/development_dependencies.sha256`. From the training root, run `sha256sum --check control/development_dependencies.sha256` to verify every application dependency. The file covers the controller, native scheduler observer, accounting, summary, serving qualifier, and the existing release modules.
2. Before measuring any method, complete its two-prompt parity check using the precise environment for that method. The extended harness rechecks both parity-stage receipts, the release weights, and the hashes of the input panel and software.
3. From an H100 allocation, run the controller below with the deployment parent on `PYTHONPATH`. Use the installed baseline Python interpreter to launch the controller. The controller selects the appropriate environment for each method.

```sh
export PYTHONPATH="$HPML_TRAIN_ROOT/control"
"$HPML_TRAIN_ROOT/envs/baselines-torch291-cu126/bin/python" \
    "$HPML_TRAIN_ROOT/control/run_released_development.py" \
    --root "$HPML_TRAIN_ROOT" --gates "$TWO_PROMPT_PARITY" --output "$DEV_RESULTS"
```

The schedule audits each drafter once and runs three timed repetitions. Each repetition cycles through all five methods in a different order. Each method gets a separate target-only process and a separate draft process on the same physical H100. The order of those two processes alternates. Every new process warms both qualification prompts before the measured prompts. The controller records completed rows, preserves partial work on interruption, and repeats a partial timing pair if a new allocation supplies a different GPU.

The 2,048-token cap follows the earlier trial. Each model uses the frozen Qwen non-thinking template, greedy decoding, native stop token IDs, a single request at a time, and an 8,192-token context limit. Measurements cover tokenized request submission through returned token IDs, including prefill and decoding. GPU synchronization brackets each request. Prompt tokenization, model loading, warmup, diagnostic tracing and text rendering occur outside the timing interval.

## Interpreting the measurements

The diagnostic process records the target’s initial token and each native verification round. For Transformers, the observer reads the submitted block and the target’s greedy predictions at the verifier boundary. For vLLM, the observer reads scheduled draft widths, invalid padding counts and sampled token IDs before the scheduler trims the response. Every audited token must match the returned completion. A full accepted block can produce a bonus token. A rejected proposal can produce a correction token. A terminal stop or the output cap can discard a verifier prediction or some accepted proposals. The output therefore reports submitted proposals, pre-stop acceptance, accepted tokens that reached the output, emitted bonuses, emitted corrections and target-only tokens separately. Terminal stop IDs count toward the reported emitted length.

The summary pairs every AR and draft output with its audit. It requires the same greedy IDs on all 32 prompts in all three repetitions, even if prefill, cap or EOS restricts observable acceptance. Corpus-level throughput divides total emitted tokens by total request time. Each speedup divides the same method’s target-only time by its draft time. The output reports each source and each repetition alongside the pooled estimate. Diagnostic counts represent one audit per prompt.

| Comparison | Attribution supported by these runs |
| --- | --- |
| DeepSpec DFlash and DSpark | The same reference evaluator family, target, five-layer body and published training corpus narrow the comparison. DSpark changes the token transition head, confidence training and objective. Their difference describes the combined method. |
| DeepSpec EAGLE-3, DFlash and DSpark | All three use the common DeepSpec training corpus. Draft depth, proposal formation and objectives differ. The EAGLE-3 model uses one layer and five feature taps. |
| Author DFlash and DeepSpec DFlash | The checkpoints use different training data, block conventions and inference implementations. Author DFlash uses a block-16 checkpoint at block eight. Both propose up to seven tokens in this panel. |
| Red Hat P-EAGLE and the DeepSpec methods | The P-EAGLE checkpoint used reasoning-enabled regeneration and a separate training mixture. Its native vLLM V1 serving path also changes system performance. Its speedup uses its own vLLM AR process. |

The four Transformers measurements describe eager SDPA reference implementations. P-EAGLE uses patched vLLM V1 with parallel drafting, synchronous scheduling, and prefix caching disabled. Record these conditions with every result. Acceptance differences between released checkpoints include their original training recipes. A controlled training comparison requires matched initial conditions, data, exposure and scoring.

## Separate optimized serving checks

The pinned vLLM source registers the author DFlash loader and the DeepSpec DSpark loader. Its V2 speculator uses distinct anchor semantics for those two algorithms. The dedicated probe uses the installed patched serving environment, the same Qwen target, a target-only V2 reference, exact native scheduler counts and the two qualification prompts. The probe checks output equality and observes a real seven-proposal round. GPU qualification remains pending until it writes the passing receipt.

```sh
for stage in ar draft compare; do
    "$HPML_ROOT/envs/hspec-cu129-py313/bin/python" -m training.qualify_development_serving "$stage" \
        --method "$METHOD" --root "$HPML_TRAIN_ROOT" --gates "$TWO_PROMPT_PARITY" --output "$V2_QUALIFICATION"
done
```

Select `dflash-author` or `dspark` for `METHOD`. The DSpark serving loader explicitly skips the confidence-head weights during inference. The primary DeepSpec DFlash release has rank zero and omits learned Markov weights, whereas the pinned DSpark serving loader constructs a Markov head. The controlled five-tap EAGLE config uses its own target-layer and projection convention. Both releases require their own parameter mapping and output checks before they enter an optimized serving comparison. P-EAGLE’s native V1 run already uses its registered serving backend.
