# Can a correction save a drafter pass?

This study tests two questions separately. The first asks whether a trained parallel predictor can reuse work after Qwen rejects a token. The second asks how much a compact predictor can learn from the existing training conversations. Both experiments use frozen Qwen3-8B. These development prompts have already served earlier experiments. A final evaluation needs unseen prompts.

## Measure the mechanism with released weights

The primary comparison uses the same released DSpark weights and the same physical GPU for both paths. The `fresh` path runs the drafter at the start of every round. The `supported` path can reuse the remainder of a block once. Every path asks Qwen to check the proposed tokens.

DSpark computes one base vocabulary score vector for each of seven positions. Its first-order prediction layer adds a score vector that depends on the preceding token. For fixed base scores and deterministic greedy selection, the previous token determines the next choice.

For example, suppose Qwen accepts positions 1 and 2 and supplies a correction at position 3. Four saved positions remain. We apply the first-order layer at position 4 using Qwen's correction. If the winner at position 4 matches the old prediction, position 5 sees the same predecessor as before. Applying that reasoning at each successive position recovers the old suffix under the saved scores. A fresh backbone pass may produce different scores.

The primary rule requires at least four remaining positions and a match at the repaired position. Qwen must also have predicted the next two draft tokens under the rejected history. Those two votes supply evidence about the usefulness of a suffix. They confer no authority to commit a token. The verifier discards its rejected key and value entries and rechecks the new draft from the corrected prefix. The drafter collects committed features from both rounds before its next fresh pass.

| Policy | Action after a correction |
| --- | --- |
| `fresh` | Run the full drafter on the new prefix. |
| `copy` | Propose the unused suffix whenever one remains. |
| `repair` | Recompute the first-order choices on every remaining saved score vector. |
| `agreement` | Copy at least four remaining guesses when Qwen agreed with the first two under the rejected history. |
| `rejoin` | Copy at least four remaining guesses when the first repaired choice matches. |
| `supported` | Require both checks and at least four remaining guesses. |

The first screen also runs the released DeepSpec DFlash and EAGLE-3 models, the locally trained DFlash and DSpark models, and serial Qwen. The shape control asks Qwen to process an eight-row block with dummy continuation tokens and retain only its first prediction. That isolates numerical changes associated with verification shape. The ordinary one-token path supplies the speed reference.

Every method uses batch size one, greedy selection, the same non-thinking template, BF16, SDPA attention and a limit of 128 new tokens. Each parallel method can propose up to seven tokens. The pilot holds confidence scheduling off to isolate the intervention. The DeepSpec DFlash checkpoint and the authors' original 16-row checkpoint have distinct implementations. P-EAGLE uses a separate serving backend. Report backend and scheduling differences explicitly.

Each GPU runs two warm prompts, then ten exposed prompts twice per method. The second repeat reverses prompt and within-model policy order. Each model runs in a separate group, so inter-model timings can include temporal effects. A final serial pass measures drift. Timing covers prompt processing through returned token IDs, with GPU synchronization at both boundaries. Startup, tokenization, warmups and audit traces fall outside this interval.

Compute throughput as total returned tokens divided by total elapsed request time. On one GPU, compute GPU-seconds per thousand output tokens as 1,000 divided by that throughput. These two summaries express one observation. Count matching output sequences and the earliest mismatching index. Resample complete prompts with both repeats together to describe uncertainty. Ten prompts provide a diagnostic sample. A mismatch prevents a claim of identical greedy behavior on the full panel. A gain over serial Qwen establishes only the comparison to serial Qwen. The reuse claim requires a gain over fresh DSpark under the same setup.

## Measure the learning recipe

The compact drafter starts with 68,254,720 randomly initialized parameters. It uses frozen target input embeddings, output weights and features from Qwen layers 1, 17 and 33, counting from zero. It reads at most 32 committed positions before the anchor and the anchor token embedding. Two layers of width 1,024 process seven future positions jointly. A rank-128 update uses the preceding token at each step. The teacher supplies all labels and receives no gradients.

The frozen split contains 18,618 training turns from 12,076 conversations and 2,098 validation turns from 1,342 conversations. Each optimizer update averages eight turns. For each turn, a seeded draw chooses up to 64 distinct assistant positions. A prediction window contains up to seven positions and ends at the answer boundary. Across 2,304 updates the experiment uses 18,432 distinct turns, 1,167,256 anchors and 8,105,875 prediction labels. Overlapping windows can use the same answer token more than once.

Each loss gives forward KL divergence from the teacher a coefficient of 0.75. Cross-entropy on the teacher's greedy choice and cosine distance to its final hidden state each have a coefficient of 0.25. For the zero-based slot j, the primary objective weights valid positions by exp(−j / 2.5). It multiplies slot zero by 1.5. A mismatch between any earlier stored token and Qwen's greedy choice reduces the remaining weights by a factor of four. That test measures consistency with the stored prefix. Live draft acceptance requires an independent rollout. Normalize by the sum of weights in each turn.

The uniform control gives each valid position equal weight, with the same initialization seed, turns, cuts, loss components and update schedule. Compare the two at step 256 on the same 128 fixed validation positions. The primary screening metric counts first-position matches. Also report second-position matches with a reference predecessor and unweighted mean KL. The control changes all weighting factors together. A win for the primary recipe would support the combined change.

AdamW uses betas 0.9 and 0.95, weight decay 0.01 and a gradient norm limit of one. The learning rate rises linearly for 64 steps to 0.0004 and falls by cosine decay to 0.00004 at step 2,304. Validation selects by first-position matches, then second-position matches and then lower unweighted mean KL. Each completed run evaluates its selected checkpoint on the development prompts. Only a later comparison that loads the selected model alongside the released competitors on a shared card can rank them.

## Match the DSpark objective on Compact

The new runs initialize the same two-layer model with seed 42. A linear head predicts the overlap between the Qwen and draft distributions from the slot state and predecessor features. The new head adds 4,225 trainable parameters. The shared weights initialize before that head.

We use the [DeepSpec Qwen3-8B configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_8b.py) for the loss. Cross-entropy on the recorded token has weight 0.1. Full-vocabulary L1 distance has weight 0.9. Binary cross-entropy for the confidence prediction has weight one. Its target equals one minus half the detached L1 distance. The weight of slot j is exp(−j/4), starting at zero. Each turn contributes equally to the update. The projection runs in pieces, preserving the denominator across the whole turn.

The matched runs keep the optimizer, eight-turn update, order and 2,304-step schedule above. The first caps each turn at 64 starts. The second nests these draws in a set of up to 512. The assistant-only variant requires two adjacent assistant tokens. The authors also used a larger model, a global batch of 512, ten epochs and a different optimizer schedule. The [reference check](../../tests/check_overlap_reference.py) tests the actual DeepSpec loss and parameter gradients on shared toy inputs.

We select by the total consecutive greedy matches on 128 registered windows. Ties go to more two-token matches, then more first-token matches. The model supplies its own previous predictions. The 256 additional conversations stay outside selection. Keep the fixed checkpoints for comparisons at equal training progress. CPU pilots stop after 256 updates of the same schedule. Each pilot runs independently of the full GPU training.

The depth study crosses DSpark proposal depths of 7, 11 and 15 with 15 and 31 verification nodes. Each graph must recover its own dense greedy chain before timing. The width replay also tests a decision based on the previous proposal after a correction. The vocabulary replay draws its frequent tokens only from the frozen training order. It can add the last 512 input tokens and the 16 leading alternatives at each of the last 32 verified positions. Qwen always uses its full vocabulary.

## Secondary tests

The A6000 screen reached all seven correct guesses in 134 of 442 fresh DSpark rounds. The second experiment asks whether a block trained for seven predictions can cover 15 at inference. The directed mask lets the extra queries read committed history and the seven original positions. Its first seven queries keep their original attention neighborhood. This property constrains the graph. The arithmetic can still drift.

The `open` control gives every position full visibility within its own block. The `read` queries access only history and the original seven. The `stair` extension also sees earlier additional positions and itself. The `tail` extension lets the new queries read each other. The earlier simulation in job 14370998 truncates the fifteen-position scores for its eleven-guess control. The subsequent depth experiment computes all three lengths separately. The `core_equal` field compares the first seven guesses across lengths. The `dense_matches` field compares the candidate table with the full chain at one length. The authors' original DFlash has a separate 16th row for the anchor.

The `index` variant keeps the 64 highest base scores for each position. On those candidates, a first-order head defines a function from predecessor index to successor index. The parallel prefix algorithm composes adjacent functions in four doubling stages for 15 guesses. It returns the same path as greedy lookup on those fixed tables. Truncation, ties and lower-precision matrix products can change a draft. Qwen still verifies the resulting token IDs. Prior work includes [corrective prefix attention](https://arxiv.org/abs/2611.31112) and [ReAnchor](https://arxiv.org/abs/2610.26531).

In the controlled experiment, `target/hf` is ordinary Transformers. `target/graph` uses standard PyTorch projections in a captured single-token decoder. `target/serial` uses a captured single-token decoder with the same fixed reduction order as the speculative verifier. The latter supplies the within-backend reference. Check `diagnosis.json` for per-width arithmetic and `receipt.json` for both native and controlled matches. Compare complete timing against every relevant serial reference.

The original recipe comparison ended its equal-weight control at 256 updates. Equal weighting scored 43/128 first-token matches versus 40/128 for prefix weighting. The extension to 2,304 updates follows that observation. `continue_control.py` validates the full original signature and copies both the checkpoint and optimizer into a distinct run. It changes only the early stop limit. The primary and extended controls use the same sampling order. This follow-up is exploratory.

## Run and verify

Set `HPML_TRAIN_ROOT` to the existing directory with the approved teacher snapshot, released checkpoints, original source checkouts, `data/local-round1` and the `baselines-torch291-cu126` environment. Each script expects the frozen assets in [the catalog](../released_qwen3_8b.json). The CPU simulations also need the original greedy references identified by `trajectory.TRACE`. Keep this study separate from any active data writer.

1. Stage a clean release from the repository root. Use a new, empty source directory for every revision.

```bash
set -euo pipefail
export REUSE_COMMIT="$(git rev-parse HEAD)"
study="$HPML_TRAIN_ROOT/research-reuse-dec12"
mkdir -p "$study/source" "$study/logs"
release="$study/source/$REUSE_COMMIT"
mkdir "$release"
git archive HEAD training tests | tar -x -C "$release"
cd "$release"
find . -type f ! -name release.sha256 -print0 | sort -z | xargs -0 sha256sum > release.sha256
sha256sum --check --quiet release.sha256
```

2. Select one experiment at a time. The examples use one A6000 per GPU job. For L40S or L40, change the resource type to `l40s` or `l40` and the positional argument to `L40S` or `L40`. Use the batch scripts on the cluster under the applicable account and partition.

```bash
sbatch --gres=gpu:A6000:1 training/reuse/pilot.sbatch A6000
sbatch --gres=gpu:A6000:1 training/reuse/train.sbatch A6000 prefix 2304
sbatch --gres=gpu:A6000:1 training/reuse/train.sbatch A6000 uniform 256
sbatch training/reuse/trajectory.sbatch
sbatch training/reuse/extension.sbatch
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000
```

3. On a CPU node with verified weights, run `python -m training.reuse.check_wide --root "$HPML_TRAIN_ROOT"`. Once the compact model has a verified `trained.json` and `selected.pt`, pass its folder to the shared comparison.

```bash
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --wide --compact "$compact"
```

4. When SLURM signals an approaching time limit, wait for the training process to save its last completed update and exit with code 75. Submit the original request from the same release with the same arguments. The trainer checks the signature, optimizer and random state before advancing. A completed `evaluated.json` ends that run.

5. On a completed folder, regenerate the [compact research tables](../../measurements/results/qwen3-draft-reuse/README.md). Keep comparisons within each allocation.

```bash
python -m training.reuse.summarize "$folder"
python -m training.reuse.export "$folder" > "$table"
```

Run the focused tests from the repository root in an environment with PyTorch. The pinned Transformers environment also exercises the Qwen3 cache test.

```bash
for name in compact continue_control extension greedy_reuse reuse_summary static_qwen trajectory wide; do
    python -B -m unittest discover -s tests -p "test_${name}.py"
done
```

## Compare trained drafters and search policies

The early training comparison crosses the original and DSpark objectives with caps of 64 and 512 starting positions. A fifth arm samples a start only after an assistant token. All five use the first 2,048 turns and stop at update 256 of the original schedule. The CPU runs keep the same model size as the full fits.

The timing script checks the weights against the validation replay. For a comparison at update 2,304, supply the original and two matched overlap training directories. At update 256, supply the four original directories or include the fifth directory with the 512-start prefix control. These directories contain the corresponding training receipts. Set `panel` to the registered validation folder and `replay` to the diagnostic output from those exact fixed checkpoints.

```bash
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --mtp --count 30 \
    --recipe-runs "${folders[@]}" --recipe-panel "$panel" --final-replay "$replay"
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --search-sweep --count 30
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --vocabulary --count 30
```

The search comparison holds the transition table fixed within a proposal. It tests best-first search at three depths and two widths. For eleven-position DSpark and fifteen-position DSpine, a paired control always gathers the cache after verification. The second implementation first checks whether it can leave a prefix in place. The vocabulary comparison packs frequent output rows once and times each request with all context updates included.

To reproduce the ten-prompt [paired timing intervals](../../measurements/results/qwen3-draft-reuse/prompt-intervals.csv), run the following command from the repository root. Each of the 92,378 possible count vectors receives its exact multinomial weight.

```bash
python3 -m training.reuse.prompt_interval measurements/results/qwen3-draft-reuse
```

The sixth CPU pilot uses the same 64 starts as the overlap run and stops the confidence gradient at the two shared inputs. The confidence head still learns from the overlap target. Include all six fixed checkpoints in a fresh validation replay to compare this pilot alongside the previous five. The receipt check identifies each model by its initialization, order, configuration and source revision.

The history experiment gives the two drafters a list of 8,192 or 32,768 frequent tokens. Both can add the last 512 tokens of a request and the leading 16 predictions from each of 32 committed verifier rows. The wider history stores 48 committed rows. The alternative uses 32 committed rows plus the last verification's discarded predictions. The discarded predictions expire after a single round. Both policies have space for 1,280 additional identifiers. The timing interval includes selection, duplicate filtering, weight gathering and greedy verification. Greedy Qwen always scores all output tokens.

Run the CPU checks before the paired timing comparison. To reproduce the discarded scores, run the first command on its own and again with `--transfer "$transfer"` for the other twenty answers. The one-round study also tests one, four and sixteen suggestions per row on both drafters. It uses the same two panels.

```bash
sbatch training/reuse/offpath.sbatch
sbatch training/reuse/one_round.sbatch
sbatch training/reuse/check_narrow.sbatch --history
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --history --count 30
python3 -m training.reuse.history_summary measurements/results/qwen3-draft-reuse
```

The last command compares all 30 recorded answers with the full eleven-slot chain. It holds the three prompts in each benchmark together when resampling the ten benchmarks. The paired bootstrap counts Qwen calls. Only the device comparison measures elapsed time.

### Which tokens survive a tie

The CPU replay keeps the lowest token IDs when scores tie at the sixteenth place. The first version of the live projection used the device's choice among tied scores. On a constructed row with eleven higher scores and a tie for the last five places, the two paths selected different sets.

The revised projection keeps every score above the cutoff and fills the remaining places in global token order. Each warmup checks the retained prompt predictions against the CPU rule. The timed path includes both selection steps. Jobs 14373751 and 14374061 use the earlier code. Keep those measurements separate when estimating the effect of the revised lists. The full-vocabulary baselines retain their own selection routines.

## Repeated training on the same turns

The nine-pass experiment uses the first 2,048 turns from the 64-start overlap run. Each model starts from seed 42 and sees the same order of turns. We reshuffle those turns at the start of each later pass. Every run uses eight turns per update, 256 updates per pass and the original 2,304-update learning-rate schedule. We keep the short windows at the end of each answer fixed. All three models therefore receive 129,260 starts and 897,637 valid token labels per pass.

- The fixed sampler repeats every position from the first pass.
- The redraw sampler draws a fresh set of full windows on each later pass. A new draw can include positions from earlier passes.
- The cycle sampler follows one random permutation of eligible starts. It visits all of them before reusing a full window. Adjacent windows can share token labels, so we measure coverage of starts and tokens separately.

The comparison between fixed and redraw isolates the effect of new starts. The comparison between redraw and cycle measures the effect of delaying repeat starts. The original one-pass fit covers 18,432 distinct turns. Comparing it with a nine-pass fit changes the diversity of the examples and how often we use them.

For the three repeated runs, use training revision `4484310`. In its staged directory, check the coverage from the frozen data and submit each rule once.

```bash
python -B -m training.reuse.revisit --root "$root"
for rule in fixed redraw cycle; do
    sbatch training/reuse/overlap.sbatch 64 matched "$panel" "$rule"
done
```

For the final comparison, replay the original 64-start overlap weights and the three new `last.pt` files at update 2,304. Use the same four training directories and the new replay with `--recipe-runs` in the timing command above. The timing code verifies the source revision, data order, supervision counts and validation weights for the repeated runs.

## What information survives a rejected draft?

The one-round comparison isolates the source of each stored token. Both policies reserve 16 extra places and expire the list after one round. The first keeps each discarded input token. The second keeps Qwen's prediction immediately after that input. Qwen has already selected those predictions during verification. Neither policy copies rejected states into the attention cache.

We run the pair with two starting lists. The first combines frequent training tokens with the last 512 tokens of the request. The second adds 16 alternatives from each of 32 committed Qwen rows. Each list has its own control with zero carried tokens. The seventh variant keeps 16 candidates per discarded input in addition to the committed history.

A proposed token already belonged to the previous list. While the list retains that token, copying it adds no candidate. Qwen scores the full vocabulary and can therefore suggest a new token. We count the identifiers that enter the list, the first correct tokens they make available and the accepted predictions that use them. The replay reconstructs a rejected path only after the proposal and the correction are fixed.

[NanoSpec](https://arxiv.org/html/2605.26444v2) updates a running vocabulary with draft candidates and target predictions. [Token Recycling](https://arxiv.org/abs/2408.08696) stores target alternatives for later proposals. Our comparison measures the contribution of one token per discarded row for two fixed drafters. A reproduction of NanoSpec would also need its prefill selection, recency rule and GPU implementation.

For each frequency cap, compare the same seven policies on both drafters. The CPU replay covers both caps in one job per panel. The real-model checks and the interleaved GPU measurements use one cap per allocation.

```bash
sbatch training/reuse/one_round.sbatch --suffix-ids
sbatch training/reuse/one_round.sbatch --suffix-ids --transfer "$transfer"
sbatch training/reuse/check_narrow.sbatch --suffix-ids 8192
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --suffix-ids 8192 --count 30
```

For the larger list, use 32768 in both the real-model check and the paired timing command.

### Can the corrected draft use the discarded Qwen states?

We keep the original eleven-token DSpark chain to identify the first error in each proposal. At that error, Qwen supplies a correction. The next draft starts from the corrected prefix. Each of its eleven queries can read the Qwen states from the discarded suffix once. The replay reconstructs those states on a private copy of the prefix. The first discarded token occupies the same position as the correction.

We hold the sixteen candidate IDs at each position fixed. The model scores the candidates using a weighted sum of discarded states and the original output projection. Two coefficients scale the current scores and the contribution from the discarded states. Two more determine how position and similarity to the new query affect the weights. Qwen retains only the accepted prefix in its cache.

We compare three scales for the original scores. We keep the original scale, halve it or fit a scale from data. Another control uses position alone to weight the discarded states. To test the source of the signal, we substitute an equal number of recent accepted states. To test the importance of matching keys to values, we reverse only the keys. [ReTrace](https://arxiv.org/abs/2608.29748) passes information from discarded states into the draft input. [Carryover](https://arxiv.org/abs/2609.14717) adds temporary context to the drafter. Our test measures how much information the discarded states contribute when the model can only reorder current candidates.

Run `sbatch training/reuse/rejected_memory.sbatch "$transfer"` to fit the coefficients on ten development prompts and evaluate twenty others. Each fit uses the reference path up to the first missing candidate. The evaluation compares trees with 15 and 31 nodes at the same corrections. The output in `memory.csv` counts the tokens returned in the next round, including the correction or bonus from Qwen. The paired 95% intervals in `paired.csv` use 10,000 draws of two whole prompts per benchmark with replacement. Each draw keeps all the corrections for a prompt together.

These measurements describe one round at a time. An end-to-end comparison also needs to follow the starts that each method visits and measure the cost of carrying and reading the states.

## GPU time per correct answer

The complete-answer comparison uses the screened GSM8K development questions in `$panel`. Each question appears twice, once in each order. The model can generate up to 2,048 tokens. The grader checks the number in the last box after Qwen emits its stop token. Time spent on wrong, unboxed, malformed and unfinished answers stays in the numerator. Each group of four in vLLM incurs one batch time.

For a short check, run the first four questions. Use the measured time to set the requested duration for the full 32 questions on the same GPU type. The fourth argument accepts the original compact checkpoint. An empty argument leaves that model out. The fifth argument selects the number of frequent tokens. Omitting the fifth argument reproduces the original comparison.

```bash
sbatch --gres=gpu:A6000:1 training/reuse/solve.sbatch A6000 4 "$panel" "" 8192
sbatch --gres=gpu:A6000:1 training/reuse/solve.sbatch A6000 32 "$panel" "" 8192
```

The `totals.csv` file reports exact speed ratios for matching outputs. The `task-cost.csv` file compares the fraction correct and GPU time per correct answer for each pair. A positive value for `saved_per_correct_pct` means that the first method spent less time per correct answer. Check the accuracy difference in percentage points, the gains and losses and the number of identical outputs alongside that value. These comparisons describe the development panel.

The paired bootstrap draws 10,000 samples. Each draw keeps both repeats together. For single requests we resample questions within the four length groups. For batches of four we resample whole batches. Each batch contains one question from each length group. The four-question check has one batch, so we omit intervals. If either method gets zero answers right in any draw, the cost interval stays empty. The table reports how many draws had a defined comparison.

## Comparing two and four layers

The depth experiment starts two additional mixer layers at the identity. We initialize the entire two-layer model from seed 42. For each new mixer, we draw its weights from a separate random stream and set the two output projections to zero. The attention and feed-forward residuals therefore start at zero. The first optimizer update changes the output projections. The remaining weights in each added layer can then receive gradients.

With the confidence head, the parameter count goes from 68,258,945 to 95,526,017. The number of predicted positions stays at seven. The two models share the same initial parameters wherever the shapes agree. The test compares the predicted states, predecessor corrections and confidence logits at full size on synthetic inputs in FP32 and mixed BF16. The extra parameters also change the norm used for gradient clipping. We record that norm at every update.

The training recipe comes from the original 128 selection windows at update 2,304. Rank the models by the total number of consecutive matches. Break ties using the number of windows with two or more matches, then the number with any match. An exact tie follows the order in `capacity.PRIMARY` and then `revisit.RULES`. The replay includes the original objective and both matched overlap fits. A second comparison can also include all three repeated runs. The 256 additional windows stay outside the ranking.

For the depth experiment, supply the original feature panel and a single replay of the eligible final weights. The run records the selected two-layer weight digest and initializes all four layers from scratch. Submit from the same release to resume an interrupted run.

```bash
sbatch --job-name=hpml-depth-fit training/reuse/overlap.sbatch --capacity "$panel" "$selection_replay"
```

Use the same two training directories and the same validation panel for the paired speed comparison. The timing job checks that the smaller model agrees with its selection replay and that both training runs consumed identical numbers of tokens and labels.

```bash
sbatch training/reuse/diagnostic.sbatch --compact "$small/last.pt" "$deep/last.pt" --replay "$panel"
sbatch --gres=gpu:A6000:1 training/reuse/controlled.sbatch A6000 --joint --mtp \
       --recipe-runs "$small" "$deep" --recipe-panel "$panel" --count 30 \
       --capacity-replay "$selection_replay" --final-replay "$paired_replay"
```

Use training revision `450fa67` for the deeper model. The second command takes the paired replay from the first command and the earlier replay used for selection. Report both the time to train and the elapsed request time on the same card for the two trained models.

### Measuring the effect of one correction

Add `--trace-ranks` to a compact validation replay with `--replay "$panel"`. After the draft is complete, the diagnostic holds its position scores fixed. It records the rank of each greedy Qwen token when the preceding token is correct. Rank ties favor the smaller token ID. The first rank greater than one must reproduce the original match length. The additional computation runs only during validation.

Run `python3 -m training.reuse.on_path "$panel" --replay "$paired_replay"` to compare two hypothetical trees with fourteen nodes each. One tree follows both leading choices at the root for seven positions. The other places a single second choice at each of the seven positions along the main path. The summary also counts how far the model would advance with the opening token supplied or its first mistake corrected. A supplied token contributes to the total. The analysis leaves the checkpoint selection and the GPU timings unchanged.

### Measuring projection rounding in Compact

NarrowSpec, Section 2.3, precomputes the product of two output matrices. Compact also uses a learned RMS normalization and predecessor scores. We compute `W diag(gamma) P` once in FP32, then store the result in BF16. For each slot `x`, divide the base scores by `sqrt(mean((P x)^2) + epsilon)` before adding the transition scores. The output matrix now has 1,024 inputs per token. Qwen keeps its original 4,096 inputs and full vocabulary.

1. Set `panel` to the saved features from job 14371435 and `original` to the paired replay from job 14392844.
2. From the release directory, submit the CPU check.

```bash
sbatch training/reuse/ranking_probe.sbatch fold "$panel" "$original"
```

3. In `paired.csv`, compare consecutive matches for the two chains and the two 31-candidate trees. The program first verifies every unmodified chain against the recorded checkpoint. It uses all 256 additional groups. The `keep` columns protect the seven greedy choices and then fill the remaining positions in score order. Each displaced path takes one position in the original tree.

The matrix product preserves the formula in real arithmetic. In BF16 the operations round at different points. The recorded differences in scores and paths measure this effect. Check live request time separately.

### Timing the folded projection

1. Set `panel` to the frozen arithmetic study. From the release directory, run the CPU check with the original Qwen and Compact weights.

```bash
sbatch training/reuse/check_native.sbatch "$panel" fold
```

2. After the CPU check, compare the original Compact chain with the two captured chains and the two 31-candidate trees. Each GPU allocation also runs ordinary generation and our original drafter through Transformers. Use the same verified release for each command.

```bash
sbatch training/reuse/native.sbatch fold 8 "$panel"
sbatch training/reuse/native.sbatch fold 30 "$panel"
```

3. For the complete arithmetic answers, report GPU time per correct attempt, counting the time spent on all attempts. Report per-token cost and exact agreement with ordinary Qwen separately. Pair the original and folded chains at the same capture setting. Compare both trees at the same width. Keep the native comparison and controlled comparison distinct.

Each warmup checks both captured proposals against their corresponding eager implementation. Each controlled arm must produce repeatable verification paths and the same controlled answer as serial Qwen. The folding test stores the additional matrix size in bytes and the time to assemble it once in `controlled/checks.json`. A separate test compares both output paths on the same seven vectors with alternating order. Each of eight paired measurements averages 16 graph replays. For a workload with multiple requests, add the one-time preparation cost once to the total folded request time.

### Reproducing a CPU disagreement

Two replays of the same public replacement weights disagree on one additional validation window. Keep the two checkpoints, saved Qwen vectors, software revision and thread count fixed. Request only CPUs on each node type. The A6000 constraint identifies hosts with the earlier CPU configuration.

1. Set `study` to the experiment directory and use the frozen panel from job 14371435. From the checked release directory, run these commands.

```bash
panel="$study/offline/cee8f2a1f9714c5394acd5f6bdaae3e4c9041f2c/14371435-0"
original="$study/training/adcd65113cab0e5d2965c3a8cb53231b0b829254/A6000-prefix-2304/last.pt"
public="$study/training/c4b6dda84a312ff12b0161345ed35226227fe735/A6000-matched-extra/last.pt"
window=e54bff1fd61c1167d3489aceebf177d9f661747a71f6c81625b5d245bf05a514
for host in mem512 A6000; do
    sbatch --constraint="$host" --cpus-per-task=16 training/reuse/diagnostic.sbatch \
        --replay "$panel" --trace-window "$window" --compact "$original" "$public"
done
```

2. Check the model digests and panel digest in each `complete.json`. Compare the per-window results in `predictions.jsonl` for each model and both validation groups.
3. In `rounding.json`, compare the CPU models and the second proposal on the recorded window. A positive gap means Qwen's token has the highest score. At zero the smallest token ID wins the tie. A negative gap favors a competitor.

The diagnostic runs after scoring. It first reproduces the recorded prefix. It then forces the math attention backend, disables oneDNN or promotes the same BF16 values to FP32 in three independent passes. The trace keeps the unmodified greedy labels in every pass. A shared outcome under a given setting can narrow the cause. These single-window interventions leave the full replay totals unchanged.

## How much weight should alternative paths receive?

We compare the unmodified tree search with two versions that divide the transition scores by 1.5 or 2 before normalization. The divisor changes how many nodes the search assigns to competing paths. Each row keeps the same leading token. Qwen verifies the resulting tree with its ordinary greedy rule.

We run all three settings at 15 and 31 nodes with DSpark at depths eleven and fifteen and with DSpine at depth fifteen. The same allocation also runs the original chains, DFlash, XPress and serial Qwen. The preflight check compares the candidate IDs and unscaled transition scores exactly within each family. It reconstructs each tree independently from the scaled probabilities. With two warmup prompts the comparison produces 36 checks across the 18 trees.

1. Run `sbatch training/reuse/check_narrow.sbatch --tree-temperature` to check the loaded weights and token histories on a CPU node.
2. Run `sbatch --gres=gpu:1 --constraint='A6000|l40|l40s' training/reuse/controlled.sbatch auto --joint --tree-temperature --count 30` to measure complete requests on one RTX A6000, L40 or L40S.

Report the results of all three settings for each drafter. Pair each change with the unmodified search at the same width and depth. The timed portion includes the division, tree construction, Qwen verification and cache updates.

## How many turns contribute to each update?

The 64-start overlap comparison uses the same 18,432 turns in the same order. We draw each turn's windows using its position in that order. We average the per-turn gradients before clipping and apply AdamW after 8, 64 or 512 turns. The corresponding runs finish at updates 2,304, 288 and 36. All three runs use 1,167,256 starting positions and 8,105,875 labels.

The learning rate follows the number of turns consumed. Every run reaches 0.0004 at turn 512 and finishes at 0.00004. A batch of 512 reaches the peak on its first update. Changing the batch size also changes the number of times AdamW updates its moments and clips the gradient. The experiment measures that combined effect at a fixed amount of training data. The DSpark configuration uses 512 examples per update and ten passes over a larger collection.

Use the original 64-start overlap run for the eight-turn reference. The two additional training runs use revision `711f5f847f719dd994b5150bfc7f40fccaa9ef6c`. Set `panel` to the pinned feature directory.

```bash
sbatch training/reuse/overlap.sbatch --batch 64 "$panel"
sbatch training/reuse/overlap.sbatch --batch 512 "$panel"
```

With all three runs complete, replay their `last.pt` files together with `--trace-ranks` on the same panel. Use the three training directories and this replay with the `--recipe-runs` command. The timing script checks the training inputs, label counts, final updates and weight hashes. For these runs it records the common number of turns and each model's update count. The 256-turn evaluation falls inside the first 512-turn batch. The shared comparisons use completed batches only.

## Transferring the DSpark settings together

The compact transfer starts from random weights. It imports DeepSpec's anchor sampler and BF16 optimizer at revision `005e03b`. We keep the two-layer compact model, its seven predictions and our local Qwen turns. Each turn contains one answer and its prompt, including earlier conversation history. We keep the full token sequence as we did in the December 5–6 local DSpark run. DeepSpec's public input pipeline can train on multiple turns together and truncates each example at 4,096 tokens.

The transfer follows the single-GPU order and per-turn seeds in `train_native.py`. Each pass shuffles 18,618 turns, uses the first 18,432 and leaves 186 out. The sampler selects at most 512 preceding tokens with an adjacent assistant target. We project 64 starts at a time and keep the whole turn's denominator. Cross-entropy uses BF16 scores in this arm. The existing mixed-precision runs continue to compute cross-entropy in FP32.

We average the gradients of 512 turns per update. We clip the norm at one. AdamW uses the authors' FP32 master weights, zero weight decay and the 360-update schedule from the first step. The first 14 updates cover warmup. We evaluate consecutive matches at updates 4, 14 and each multiple of 36. The saved weights at 4, 36 and 72 make the early learning curve available for replay. The first four updates cover 2,048 turns. The earlier CPU pilots use a different permutation of the data.

1. On a CPU with the checked source available, run `PYTHONPATH=.:tests python3 tests/check_dspark_updates.py --repo "$root/sources/deepspec"`.
2. For the first 2,048 turns, run `sbatch training/reuse/overlap.sbatch --dspark-recipe "$panel" 4`.
3. With the same source and output directory, run `sbatch training/reuse/overlap.sbatch --dspark-recipe "$panel" 36` to reach the first complete pass.
4. For the second pass, use 72 as the final argument. For all ten passes, omit the update number.

The optional stopping point changes only where execution pauses. A planned pause leaves a fixed checkpoint and the optimizer state. A Slurm interruption restarts the incomplete batch from the last full update. Only the completed ten-pass run writes `trained.json`. Each new allocation checks the imported code, sampler, loss, gradients and optimizer restart before training.

We use these runs to test the settings in combination. The matched experiments above isolate the effects of the loss, coverage and number of turns per update.

The four-way timing comparison uses the transfer at revision `83ca3846848d0933598eb38fb2ca81d6d24acc0c` and the three one-pass controls at update 2,304. Replay all four `last.pt` files together after training finishes. Supply the four directories to `--recipe-runs` with the same panel and replay. The receipt records updates and consumed turns separately for every model. The ten-pass model sees ten times as many turns as each control.

## Learning from earlier continuations

Compact predicts seven tokens from the current token and up to 32 earlier Qwen states. When a phrase recurs, a previous occurrence can supply evidence about its continuation. We test whether the drafter learns to retrieve that evidence.

For a current anchor at position $a$, slot $j$ predicts token $a+j+1$, where $j$ runs from zero through six. Suppose a similar prefix ends at position $p-1$. The first slot can use the Qwen state at $p$, which contains information about token $p+1$. The second slot can use the state at $p+1$. Every value must belong to the committed history, so $p+j<a$.

Both variants compute a query for each slot and a key for each earlier position. They retrieve a weighted sum of the normalized Qwen layer 33 states in the original feature space. Each slot learns a signed weight for adding the sum to its projected state before final normalization. The weight starts at zero, which preserves the initial predictions.

- The `aligned` model uses the key at $p-1$ to retrieve the value at $p+j$.
- The `same-row` model uses the key at $p+j$ to retrieve that same value. Both models see identical value rows and have 68,517,888 trainable parameters.

For example, if the anchor is 40, a key at 35 can point to states 36 through 39 for slots zero through three. Slot four would require state 40. The mask excludes that pair because Qwen has yet to process token 40. If a slot has no eligible pair, its retrieval contributes zero.

1. On a CPU node, check both variants with `PYTHONPATH=.:tests python3 -m unittest test_continuation test_compact test_compact_graph`.
2. With `panel` set to the registered validation folder, submit `sbatch training/reuse/early.sbatch prefix 64 "$panel" matched aligned` and `sbatch training/reuse/early.sbatch prefix 64 "$panel" matched same-row`.
3. At update 256, compare both `fixed-0256.pt` files with the original 64-start prefix model. Verify that all three runs use the same 2,048 turns, 129,260 starts, 897,637 labels and 3,235,040 input tokens. Count consecutive matches on the same 128 validation windows and replay the comparison on the additional groups.

The comparison between both retrieval models isolates the shift in key position. Comparing each with the original Compact also includes the cost of the extra parameters. A deployment comparison requires timing the retrieval, drafting and Qwen verification together on the same GPU.

### Control for the number of trainable parameters

The `adapter` control uses exactly the same 68,517,888 parameters and initial tensors as `same-row`. Both variants add a gated vector to the prediction. The adapter computes this vector from the current query. The original two mixer layers still process the same compressed history. The extra adapter path has no separate access to Qwen's earlier hidden states.

For a query $x$, let $Q$ and $K$ denote the two $128\times1024$ matrices. The control computes $K^T\operatorname{SiLU}(Qx)$, projects this vector with Compact's output projection and normalizes its root mean square. A learned scalar gate controls the contribution of the update. The gate starts at zero in both variants. Both drafter variants have the same capacity by parameter count. Their arithmetic and memory traffic differ.

1. Train the control with `sbatch training/reuse/early.sbatch prefix 64 "$panel" matched adapter`. Check that the run processes 897,637 labels and 129,260 starts at update 256.
2. Replay its fixed weights alongside the original Compact and the two retrieval runs on the same additional conversation groups. Use `--continuation adapter` in `overlap.sbatch` for the corresponding 2,304-update GPU comparison.
3. Compare the number of leading proposals that match greedy Qwen. Measure end-to-end time on a common GPU before comparing inference efficiency.
4. To repeat the capacity comparison, use `same-row-seed-43`, `adapter-seed-43`, `same-row-seed-44` and `adapter-seed-44` as the final argument to `early.sbatch` with 64 starts. These runs vary only the initial weights within each model. The data seed stays at 42.
5. Check that `initial_sha256` matches between retrieval and adapter within each pair and differs across seeds. Replay each `fixed-0256.pt` together with the original Compact at the corresponding seed. Keep the 256 additional groups paired across all models. Report the difference in mean consecutive matches for each seed. Repeated observations of one group across seeds count as one group when resampling.

### Combine denser supervision with a trained history read

Our original Compact gains matches when we raise the limit on sampled positions. The history read gains matches at the lower limit. The next experiment tests whether the two changes help each other. We fix the data order and initial weights at seed 42. We use the same 2,048 replies and train for 256 updates.

1. Set `panel` to the feature directory from job 14371435.
2. From the verified source directory, train both models on CPUs.

```bash
for rule in same-row adapter
do
    sbatch --time=11:55:00 --output="$study/logs/%x-%j.log" \
      training/reuse/early.sbatch prefix 512 "$panel" matched "$rule"
done
```

3. Verify 3,235,040 input tokens, 850,568 prediction starts and 5,923,351 labels in each training record. Check the hash of each fixed checkpoint against `trained.json`.
4. Replay both models with their 64-start versions and both original Compact controls. Use the same 256 additional groups and the fixed weights at update 256 for all six models.

The primary outcome is consecutive matches with 31 candidates. Compare the history read with the adapter at 512 starts. Subtract the corresponding difference at 64 starts, keeping all measurements of each group together. A positive result means that additional supervision increases the relative benefit of the history read. Report the single-path outcome and both comparisons with original Compact as well. Each interval conditions on the six fixed checkpoints. Complete GPU timings measure the cost of the added operations separately.

### Check whether training gains transfer from a chain to a tree

For a fixed search rule, we measure the additional matches from a change to training. We then measure the same gain on the original single path. Subtracting the chain gain from the tree gain describes how much the search changes the advantage of the trained model. For example, gaining ten matches on a chain and two in a tree gives a difference of −8 across the same windows.

1. Set `panel` to the original feature directory from job 14371435. Set `replay` to the diagnostic output from the corresponding fixed-update experiment.
2. Set `study_name` to `gates`, `coverage` or `history`. Put all checkpoint paths used by that diagnostic in the Bash array `weights`. The gates experiment uses original Compact, the token gate and the context gate at seed 42. The coverage experiment uses both sampling caps at each of seeds 42, 43 and 44. The history experiment uses the original, the adapter and same-position retrieval at those three seeds.
3. From the verified source directory, repeat the comparison on a CPU with the same arithmetic as the diagnostic.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --compare \
    --panel "$study_name" --features "$panel" --replay "$replay" --compact "${weights[@]}"
```

4. In `windows.csv`, check that each of the 256 additional groups contributes one row per model. The same ordinal across models refers to the same history. The code checks each checkpoint digest, the feature receipt, all original chain match lengths and all match lengths with the preceding-token correction disabled.
5. In `comparisons.csv`, read `difference` as the candidate mean minus the reference mean. The primary history comparison uses `same-row` against `adapter` at `tree31`. Additional comparisons report the original chain, 15 candidates and the change in each model's advantage between policies.

The two trees use the original scores and 16 shortlisted tokens per position. The smaller tree contains the first 15 paths of the larger one. The reference continuation enters only when scoring the proposed paths. The 95% intervals use 10,000 paired draws with seed 20261213. Each draw keeps all methods, widths and initializations for a group together. The mean over seeds describes these fitted models. The intervals describe variation across the development conversations.

### Compare the six combinations on one CPU node

A close tie in the draft scores can change a greedy prediction across processors. The combined command runs the chain and tree measurements on the same machine with the same number of threads.

1. Set `weights` to a Bash array containing the six fixed checkpoints from the density comparison. Include original Compact, the adapter and same-position retrieval at each sampling cap. Use seed 42 throughout.
2. After all six training runs finish, submit the replay from the verified source directory.

```bash
sbatch --constraint=mem512 --output="$study/logs/%x-%j.log" \
    training/reuse/diagnostic.sbatch --with-trees density "$panel" --compact "${weights[@]}"
```

3. Check the prediction records in the output folder and both CSV files in its `tree` subdirectory. The code verifies every chain match before calculating the paired differences.
4. For the primary comparison in `tree/comparisons.csv`, select `method=same-row-512`, `reference=adapter-512` and `metric=tree31`. For the change in this advantage, use `method=same-row-gain` and `reference=adapter-gain`. Each gain subtracts matches under the lower cap from matches under the higher cap on the same window.

### Measure what the trained retrieval path contributes

1. Set `panel` to the original features from 14371435 and `replay` to the five-model comparison from 14390027. Put all five fixed checkpoints in the Bash array `models`.
2. From the staged source, run the following command.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --retrieval \
    --features "$panel" --replay "$replay" --compact "${models[@]}"
```

3. Check the hashes in `study.json` and inspect `summary.csv`. The probe requires exact reproduction of the original number of consecutive matches in all 256 windows, both with and without the correction for the preceding token. Each window comes from a different conversation group.
4. Compare each trained model with the original Compact at update 256. For each retrieval model, compare the learned read with zero contribution, a uniform mean of the eligible states and the latest eligible state. Each substitution keeps the weights fixed. Slots without an eligible state always receive zero.
5. Interpret the paired differences separately for the chain and the two tree widths. The probe resamples whole groups 10,000 times with seed 20261213. The results measure dependence on the learned read at inference. The adapter training experiment measures what happens when we use the extra parameters for another computation from the beginning.

### Test whether a history weight can identify a useful token

1. Use the features and replay from the preceding retrieval comparison. Set `same_row` to the same-position checkpoint at update 256. Run the following command in the release directory.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --literal \
    --features "$panel" --replay "$replay" --compact "$same_row"
```

2. In `literal.csv`, check the five rows for each window. Each proposal keeps the learned state update. The four new methods add votes to the vocabulary scores before the correction for the preceding token. At a history position, `current` selects the token there and `next` selects its confirmed successor. The latest successor can be the current input token. The draft never sees a future label. The `mass` column measures the vote for the first target token. The `unique_best` column marks a unique lead for that token in the vote alone.
3. From the repository root, reproduce the paired comparison for job 14393674. The command checks the exact published records. Compare its output with `compact-votes-14393674-changes.csv` in the same folder.

```bash
python3 -m training.reuse.literal_summary measurements/results/qwen3-draft-reuse/compact-votes-14393674.csv
```

### Compare trained Compact variants during live decoding

The primary comparison holds the 31-candidate tree fixed and changes the model that supplies its scores. At update 256 we compare the original model, learned retrieval and the original model trained with 512 starts. At update 2,304 we compare the original model, retrieval and the adapter with the same number of parameters as retrieval. The first comparison uses the exact checkpoints from 14390027. The later comparison checks the original weights against 14372475 and reads both new fixed checkpoints from the training runs at revision `9dc735c`.

1. Stage the source and use the same `panel` directory as in the other native comparisons. For the later run, wait until both 2,304-update training runs have written `trained.json`.
2. Run the early and late comparisons with one GPU per allocation. Use a count of `30` for the mixed prompts or `8` for complete answers on the initial arithmetic questions.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch retrieval-256 8 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch retrieval-2304 8 "$panel"
```

3. For each model, compare its original chain with ordinary Qwen under the Hugging Face model. Compare its eager chain, captured chain and three trees against serial Qwen in the shared verifier. Each allocation also times ordinary Transformers generation. Include all requests in total GPU time and count only complete correct answers in the denominator for time per correct answer.
4. At fixed weights, compare ranked paths with copying after the current suffix and with copying after a proposed branch. At fixed search, compare training choices. Every controlled run must reproduce the serial tokens. The scorer checks path agreement across repeats and across the two controlled chain implementations. The original Hugging Face chain has a separate comparison with undrafted Qwen.

## Condition the predecessor correction on the current context

Compact predicts seven positions in parallel. At each position, it adds a score for the preceding token. For example, after the word “bank” the base prediction can already depend on a river or a loan. The original correction for “bank” stays the same in both contexts. We test whether the correction itself should also respond to the surrounding text.

The new drafter multiplies the 128 numbers representing the previous token by a learned scale. The context model derives the scale from each predicted state. Its control derives the scale from the preceding token embedding. Both models use the same base architecture and the same size of correction.

Let $e_p$ denote the frozen embedding of predecessor $p$, $h_i$ the predicted hidden state at position $i$, and $N$ root mean square normalization. We add the following vector of vocabulary scores to the base prediction.

$$
V\left[N(U N(e_p))\odot\left(1+\tanh(W N(s))\right)\right].
$$

Here $s=h_i$ for the context model and $s=e_p$ for the token control. The symbol $\odot$ means elementwise multiplication. Both models initialize $W$ to zero. Their initial predictions then match the original model. Each adds 524,288 trainable parameters to the original 68,254,720. The context model computes one scale per position and shares it across branches. Each branch still supplies its own preceding token.

During training, the drafter receives the recorded predecessor for each transition. During generation, it receives its own preceding prediction or the current anchor. The tree calculation evaluates multiple predecessors at once. The context model always computes its scales from the drafter's own predicted states. The evaluation code consults the reference continuation after proposing the block.

### Compare the two corrections during training

1. Set `panel` to the verified validation feature directory. Use the same random seed, initialization, training order and up to 64 starts per reply for the original model and both gates.
2. From the verified release directory, run the two CPU pilots. Each processes 2,048 replies in 256 updates.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/early.sbatch prefix 64 "$panel" matched gate-token
sbatch --output="$study/logs/%x-%j.log" training/reuse/early.sbatch prefix 64 "$panel" matched gate-context
```

3. After both pilots finish, set `runs` to the release directory under `$study/pilot`. Set `original` to the original matched 64-start model's `fixed-0256.pt`. Replay all three models on the same saved Qwen histories.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/diagnostic.sbatch \
    --replay "$panel" --trace-ranks --compact "$original" \
    "$runs/prefix-matched-64-gate-token/fixed-0256.pt" \
    "$runs/prefix-matched-64-gate-context/fixed-0256.pt"
```

4. Compare consecutive predictions on the 128 selection windows and the 256 additional windows separately. The original model measures the effect of adding each gate. The token gate controls for the added parameters when testing the effect of context. The checkpoints and their training receipts must agree on the weight digest, inputs and training exposure.
5. For a full training comparison, use `sbatch training/reuse/overlap.sbatch --gate token "$panel"` and `sbatch training/reuse/overlap.sbatch --gate context "$panel"` on the development GPU partition. The full schedule saves the final weights at update 2,304. Each deployment comparison also needs the original Compact, the corresponding single path and ordinary Qwen on the same device.

### Apply the branch ranking rule to Compact

1. Set `weights` to the checkpoint that produced the Compact predictions in `replay`. Set `panel` to the original validation features. Run the CPU comparison from the verified release directory.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --ranking \
    --features "$panel" --replay "$replay" --compact "$weights"
```

2. Check the three agreement counts in `checks.json`. All three must be zero before using `tree.csv`. The code reproduces the original Compact predictions on the same 256 additional windows. Each window comes from a distinct group. These windows already informed development.
3. Compare the full chain with the original 15-node tree and the new 15-node search. Within the new search, vary the number of nodes at a fixed score divisor. Then hold the number of nodes fixed and change the divisor. Every version uses the same seven positions and 16 candidates per position.

The table reports total consecutive matches and the mean change per window. The 95% intervals use 10,000 paired draws of the 256 groups. A seven-token window can contribute at most seven matches. The score excludes Qwen's correction. It measures progress on fixed prefixes. Timing full answers also captures how each choice changes the next prefix.

### Test whether earlier text can improve our trained drafter

Compact is the drafter we train from scratch. A lookup finds an earlier occurrence of the text at the end of the current prefix. The test inserts up to four tokens that followed that occurrence. The tree keeps 15 or 31 distinct candidate positions. When a copied path adds a position, the lowest-ranked remaining position leaves the tree.

1. Set `baseline` to the output directory of the preceding ranking comparison for the Compact checkpoint at step 2,304. Use the same weights, features and replay.
2. From the verified release directory, run the paired comparison.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --copy \
    --features "$panel" --replay "$replay" --compact "$weights" --baseline "$baseline"
```

3. In `copy.csv`, compare each method with `original` at the same width. The code checks the original tree against the earlier scores. The columns `gained` and `lost` count windows where copying changes the length of the matching prefix. The column `replaced` counts positions that leave the tree.

The `next` rule copies one successor. The `suffix` rule copies up to four successors. Each uses the longest match of up to eight tokens and breaks ties by recency. The `unigram` control uses only the last token. The `phrase` rule requires at least two matching tokens. The `branch` rule also checks the first four ranked branches for a longer match. Each lookup draws its continuation from committed history. The scoring code uses the reference answer after the tree is complete.

The `rare` rows describe windows whose first reference token appeared at most 32 times at sampled training starts. All intervals describe this development sample. A timing comparison also needs to include the lookup and the work of preparing the tree.

### Time history lookup with our trained drafter

The `compact` profile loads the original checkpoint at update 2,304. The model digest matches the CPU replay. The native method uses our original uncaptured drafter with the Transformers version of Qwen. The controlled methods use the same Qwen verifier, which checks the proposals in a fixed arithmetic order.

1. From the release directory on a CPU node, check the unmodified chain, both tree widths and the history lookup against Qwen.

```bash
python3 -m training.reuse.native_panel cpu-check --profile compact \
    --root "$root" --study "$panel" --out "$TMPDIR/compact-check"
```

2. Submit the development comparison on one A6000, L40 or L40S. For the 30 mixed prompts, use the first command. For eight scored GSM8K prompts, use the second command.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch compact 30 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch compact 8 "$panel"
```

3. In the output directory, check `controlled/checks.json`, `totals.csv` and `comparisons.csv`. For the native version, compare `compact/native` with `target/hf`. For the controlled chain, compare `compact/graph-7` with `target/serial`. Compare each modification with both its original drafter and ordinary Qwen. Report how many answers match exactly.

For each width, the baseline orders the branches by the original scores. The suffix rule searches the committed history. The branch rule can extend the query by any of the first four ranked nodes. The GPU constructs the new paths, updates the attention mask and runs the verifier. A copied token has to pass the same check as every other candidate. Request time includes the prefix transfer, lookup and row changes.

The GPU checks use an explicit reference for every node, parent and attention mask. They also force a missing continuation into each warmup tree, then shorten the prefix and repeat the original request. The repeated check detects any stale entries from the longer history.

## Training coverage and spacing

Training starts identify the places in an answer where the drafter learns to predict the next seven tokens. When two starts lie close together, their training windows can share labels. We measure how often each answer token receives supervision.

The first comparison raises the cap from 64 to 512 starts per turn. Both schedules train on the same turns. The wider sample changes both the coverage and the number of labels. The second comparison keeps the cap at 64. A randomly shifted grid spreads the full windows across each answer. The shorter windows at the end stay fixed so that each slot receives the same number of labels.

1. Set `panel` to the previously verified validation feature directory.
2. For the 256-update CPU runs, use `sbatch training/reuse/early.sbatch prefix 64 "$panel" matched`, `sbatch training/reuse/early.sbatch prefix 64 "$panel" spread` and `sbatch training/reuse/early.sbatch prefix 512 "$panel" matched`.
3. For the full 2,304-update runs on an A6000, L40 or L40S, use `sbatch training/reuse/overlap.sbatch --prefix-spread "$panel"` and `sbatch training/reuse/overlap.sbatch --prefix-512 "$panel"`. The 512-start trainer splits the vocabulary projection into groups of 64 starts. Each group contributes its share of the loss for the complete answer.
4. To train either retrieval model on the full schedule, use `sbatch training/reuse/overlap.sbatch --continuation aligned "$panel"` or `sbatch training/reuse/overlap.sbatch --continuation same-row "$panel"`. Each run checks the label counts before saving the final training receipt.

## Repeat the coverage comparison with different starting weights

A single initialization gave 71 consecutive matches at 64 starts and 100 at 512 across the 128 selection windows. We repeat both runs with two fresh initializations. Each pair shares initial weights. All runs keep seed 42 for the training order and sample positions. Each run uses 2,048 replies and 256 AdamW updates. The larger cap increases the number of supervised labels from 897,637 to 5,923,351.

1. Set `panel` to the same validation directory as in the first coverage comparison. Run both caps for each initialization.

```bash
for seed in 43 44; do
    for cap in 64 512; do
        sbatch training/reuse/early.sbatch prefix "$cap" "$panel" matched "seed-$seed"
    done
done
```

2. In the two training receipts for each seed, check that `initial_sha256` agrees within the pair. Check that the two pairs have different hashes.
3. Use `training/reuse/diagnostic.sbatch --trace-ranks --replay "$panel" --compact` with all six `fixed-0256.pt` paths. The new runs use directories of the form `prefix-matched-64-seed-43`.
4. For each seed, compare the total number of consecutive matches at the two caps on the same 256 additional windows. Report the change for each seed and resample whole conversation groups together across seeds.

The additional windows already guided experiments. Their intervals describe variation across these groups with the three fitted pairs fixed. Six models trained on the same replies give three paired estimates of sensitivity to starting weights.

## Test extra training positions with a smaller output vocabulary

Each Compact student starts from the same random weights. Each sees the same 2,048 replies on one CPU node. A single frozen Qwen pass supplies the three students with identical features and labels. The original loss uses up to 64 starts per reply and scores all 151,936 tokens. The other two students retain that loss and add a second objective.

| Student | Additional starts | Output IDs in the additional objective |
| --- | --- | --- |
| Original | None | None |
| Repeat | Cycle through complete windows from the first 64 draws | Shared set for this reply |
| New | Use complete windows from draws 65 through 512 | Shared set for this reply |

The extra windows each have seven labels. Both students receive the same number of extra windows. We collect Qwen's two highest scoring tokens at each distinct position across both sets of extra windows. We take the union and sort by token ID. Both students use that vocabulary, including candidates from the new positions. The comparison asks whether assigning the labels at new starts helps more than revisiting the earlier starts with the same candidate set. Both students can encounter a target token in multiple windows.

We normalize the teacher and student probabilities over the shared set. At every extra slot, we weight the forward Kullback–Leibler divergence by 0.75. Cross-entropy for Qwen's best token and cosine distance to the target state each receive a weight of 0.25. We average the slots equally. The primary loss keeps its original prefix weights. The weight of the extra loss is the ratio of extra starts to primary starts, capped at one. We divide the sum of the primary loss and the weighted extra loss by one plus that weight. Generation uses the original full vocabulary.

1. In a verified source release for commit `88be95e740b772df62157fe19be1669f88c123cb`, set `study` to the experiment directory. Submit the training job from that release.

```bash
cd "$study/source/88be95e740b772df62157fe19be1669f88c123cb"
unset REUSE_COMMIT
panel="$study/offline/cee8f2a1f9714c5394acd5f6bdaae3e4c9041f2c/14371435-0"
train_id=$(sbatch --parsable training/reuse/shortlist.sbatch "$panel")
```

2. In the same shell, change to a verified evaluation release that includes `775ae0f3`. Submit the chain and tree comparisons together. The evaluation checks the training release, sampling record, checkpoint hashes and shared initialization.

```bash
cd "$study/source/775ae0f334f4ff49a60972b0a77a052cb73eda4c"
joint="$study/pilot/88be95e740b772df62157fe19be1669f88c123cb/shortlist"
sbatch --constraint=mem512 --time=01:25:00 --dependency="afterok:$train_id" \
    --kill-on-invalid-dep=yes training/reuse/diagnostic.sbatch --with-trees shortlist \
    "$panel" --compact \
    "$study/pilot/fe87a3d5e11bd112d54303201dcc4ac45e433f57/prefix-matched-64/fixed-0256.pt" \
    "$study/pilot/d259a58dcc671131beb2ff7dba35a1c60bd4a1b3/prefix-matched-512/fixed-0256.pt" \
    "$study/training/adcd65113cab0e5d2965c3a8cb53231b0b829254/A6000-prefix-2304/last.pt" \
    "$joint/original-0256.pt" "$joint/repeat-0256.pt" "$joint/new-0256.pt"
```

3. On the 256 additional groups, compare the number of consecutive chain matches for New against Repeat at update 256. Compare both with Original to estimate the net effect of adding the extra objective. Inspect the changes at 15 and 31 tree candidates on the same windows. Treat the older 64-start run as a reproduction check. The 512-start and 2,304-update runs show what the earlier training procedures achieve at different exposures.

4. In `trained.json`, divide `candidate_rows` by `auxiliary_rows` to get the mean number of classes per extra prediction. Divide `combined_positions` and `primary_positions` by 1,630,622 to measure how much of the answer text receives supervision. The class count measures the size of the student output computation. Qwen still scores the full vocabulary once per distinct extra position. The CPU timing includes shared computation and rotating execution order. Measure actual training and serving costs separately on a GPU.

## Compare each change with the released implementation and ordinary Qwen

A drafter proposes several tokens, and Qwen checks them together. The native comparisons measure the time each complete implementation takes. The controlled comparisons show how much of that change comes from the proposal rule. For DSpine, we compare our 31-node tree with Tencent's SGLang implementation and ordinary Qwen in SGLang. We then compare that tree with a 15-token chain on the same controlled verifier. The last pair shares the target arithmetic, checkpoint and runtime.

| Profile | Ordinary generation | Released drafter | Changes under test |
| --- | --- | --- | --- |
| `dspine` | SGLang, Transformers and serial Qwen in the controlled decoder | Tencent's SGLang plugin and the released weights in a 15-token chain | Trees with 15 or 31 candidates and two ranking settings at 31 |
| `dspark` | vLLM, Transformers and serial Qwen in the controlled decoder | Seven proposals in vLLM, DeepSpec and the controlled decoder | Draft length, attention mask, truncation and branch ranking |
| `serving` | vLLM | Seven proposals with DSpark and 15 with the authors' DFlash | Eleven proposals with DSpark in vLLM |
| `joint` | All three engines and serial Qwen in the controlled decoder | Both native implementations, DeepSpec and the vLLM DFlash comparison | Both sets of changes, with controlled xPress and DFlash for context |

The DSpark depth control computes eleven proposals and shows Qwen the first seven. Compare that arm with verifying all eleven to isolate the benefit of checking four additional positions. Compare it with computing seven to measure the effect of the longer draft computation on the first seven positions and on time. The vLLM comparison uses its own attention mask for both lengths. The DeepSpec measurement invokes the authors' `generate_one_sample` with the loaded weights and a confidence threshold of zero.

### Score complete answers with the faster verifier

The `cache` profile tests two ways of storing Qwen's attention state. The original code normalizes the vectors, applies position rotations and writes the key and value to the cache in separate operations. The new kernel combines those operations. Both verifiers use the same DSpine weights and the same captured draft computations.

1. On a development GPU, use the frozen GSM8K input directory to measure both verifiers. The eight-question screen includes two questions from each question-length quartile.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch cache 8 "$panel"
```

2. With the verified SGLang kernel, run the same comparison alongside ordinary SGLang and the unmodified DSpine plugin. The mirrored schedule reverses the engine order for the second repeat.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-cache 8 "$panel" "$kernel"
```

3. For each proposal rule, check the complete output tokens and the sequence of accepted proposals against both repeats. The scorer rejects a change in either quantity between the original and fused implementations. SGLang has its own ordinary Qwen control. The comparison table gives its exact answer matches and reports a speedup for identical outputs.
4. In `totals.csv`, compare `gpu_s_per_correct`, `gpu_s_per_1000` and `tokens_s`. Check the number correct and the number of capped answers. Each attempt contributes its full generation time. The score requires an end token and the correct number in the final answer box.

For the cache effect, keep the method after the slash fixed. For the tree effect, keep the verifier fixed and compare each tree with `graph-15` and serial Qwen. For the native comparison, use `sglang/dspine` and `sglang/target` on the same GPU. A single GPU runs every method at batch size one.

### Fixed analysis for the 24-question follow-up

We chose the following comparisons on December 13 before the 24-question depth runs started. The first eight questions informed development. The follow-up uses questions 9 through 32 in the frozen order. All 32 questions come from the training split of GSM8K. The 24 questions support a within-project development check. A final evaluation needs fresh data.

The primary comparison uses separate 23-position and 15-position passes in the controlled depth profile at revision `81b3732`. Both versions use the same released DSpine weights, the original scores, 31 candidates and the Qwen verifier with fused cache writes. The outcome is total GPU-seconds over all 48 attempts divided by the count of correct attempts. Include time for incomplete, unscorable and incorrect answers. If a method gets zero correct, the ratio is undefined. Record agreement against the corresponding ordinary decoder and the number of completed, correct answers before interpreting speed.

For the secondary adaptive comparison, use revision `eae2f24`. Start with 15 positions. Use 23 for the next proposal exactly when the preceding advance reached at least 16 tokens. Compare this rule first with fixed depth 23, then with fixed depth 15 in the same allocation. Keep these thresholds fixed for every question. The paired engine run also includes ordinary Transformers, ordinary SGLang, the unmodified chain in our verifier and native DSpine in SGLang.

For each contrast, compute one minus the ratio of GPU-seconds per correct answer, with the reference in the denominator. Give the numerator, denominator and difference in accuracy. Resample the six questions in each length quartile with replacement 10,000 times using seed 20261212. Keep both repeats and all methods together for each question. Report the middle 95% of the paired savings with the count of draws having a defined ratio. Keep devices and allocations separate. Treat the 31-position pass, truncated searches and score scaling as exploratory.

### Check the remaining 24 questions separately

1. After the initial eight questions, select the unscaled tree with 31 candidates and fused cache writes for the follow-up. Compare it with the same verifier running serial Qwen and the DSpine chain. Compare the tree separately with native SGLang DSpine and ordinary SGLang on the same GPU.
2. From the verified release, pass `24` for the last 24 questions in the frozen panel. The runner uses positions 8 through 31, with six questions in each length quartile. Counts of 4, 8, 16 and 32 select the corresponding prefix of the panel.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch cache 24 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-cache 24 "$panel" "$kernel"
```

3. Inspect `requests.json` for the original panel labels and compare input digests across runs. The scorer pairs each local row with its original question and answer key. Each repeat uses the full time of every attempt, including unsuccessful answers. Pair the repeats when resampling questions within a quartile.
4. Report the seconds per correct answer, correct count, end-of-sequence count, token agreement and time per 1,000 tokens for each method. Keep allocations separate. The 24 questions test transfer beyond the pilot on the same GSM8K development split.

### Reproduce the public measurements for scored answers

1. Set `folder` to the directory containing `scored.json` and `panel` to the frozen GSM8K selection. With the matching Qwen tokenizer, rerun the scorer and export the paired results.

```bash
python3 -m training.reuse.export_attempts --root "$HPML_TRAIN_ROOT" \
    --study "$panel" --folder "$folder" --out attempts.csv
```

2. Verify that each method has two rows per question. The export numbers questions from one in the original frozen order. The first eight rows of the selection serve as the initial screen. The other 24 have question numbers 9 through 32. The `reference` column identifies the serial decoder for each method. The `exact` column records whether all output tokens match that reference in the same repeat.
3. Sum the duration of every attempt before dividing by the number of correct attempts. Check the stopping and grading fields for every method. For the branch comparison, keep the verifier fixed. For the cache comparison, keep the proposal rule fixed.

The exporter reconstructs the reported totals and paired intervals from the original timings and generated token IDs. It checks the stored file digests and stops on any discrepancy. The CSV contains timing and grade data. The input and output tokens remain in the private records.

### Prepare the engines

1. Follow the [release instructions](#run-and-verify) and set `panel` to the directory containing the frozen GSM8K `panel.json`. Keep the verified model snapshots, peer sources and runtime directories in place. Use the existing [vLLM environment](../../baselines/hspec-setup.md) for DSpark and the [CUDA 12.9 image](../../baselines/sglang-setup.md) for DSpine.
2. From the release directory, run the CPU checks on both sets of inputs. The short generation check uses Qwen, DeepSpec and the controlled decoder.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/check_native.sbatch "$panel"
```

3. For DSpine, prepare the runtime on a host with network access. Submit the build and registration check to CPU nodes. The launch script checks the team's existing image by SHA-256. A rebuilt image can have a different file digest. Verify its origin and package versions before recording a new digest.

```bash
bash training/reuse/setup_native.sh
build=$(sbatch --parsable --output="$study/logs/%x-%j.log" training/reuse/build_native.sbatch)
kernel="$study/native-qwen3-8b/build/wheel-$build"
check=$(sbatch --parsable --dependency="afterok:$build" --kill-on-invalid-dep=yes \
    --output="$study/logs/%x-%j.log" training/reuse/check_plugin.sbatch "$kernel")
```

Tencent's first Qwen3-8B plugin release at `07f326a0` requires SGLang 0.5.20. We place that release and its 0.4.7 kernels before the image's Python packages. The image supplies PyTorch 2.13.0, CUDA 12.9 and FlashInfer 0.6.18. The build selects the upstream kernels for Ampere and Ada. It keeps the precise arithmetic path that the SGLang loader selects on these GPUs. Both SGLang arms use FlashInfer. The build omits the Hopper fast-math library, FlashAttention 3, FlashMLA and InfLLM. The repository records the full source revisions and verifies all seven dependency archives. The plugin source stays unchanged.

### Measure and interpret the results

1. From the same release directory, select a profile and an input set. Each allocation requests one A6000, L40 or L40S. The mixed panel has 30 exposed prompts with a 128-token limit. The scored panel uses the first 4, 8, 16 or 32 frozen GSM8K questions with a 2,048-token limit. The examples show the two separate drafter comparisons and the vLLM answer study.

```bash
sbatch --dependency="afterok:$check" --kill-on-invalid-dep=yes \
    --output="$study/logs/%x-%j.log" training/reuse/native.sbatch dspine 30 "$panel" "$kernel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch dspark 30 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch serving 32 "$panel"
```

2. In `$study/native-runs/$REUSE_COMMIT`, open the folder for the allocation. Check `scored.json`, `totals.csv` and `comparisons.csv` together. Each request includes prefill and decoding through returned token IDs. The measurements exclude startup, warmup, tokenization and rendering. The second repeat reverses the prompt order. The controlled methods also alternate within each prompt. Serving engines run in separate processes, so process order and runtime differences can affect comparisons across engines.

3. For each modified method, read the rows for its native reference, ordinary generation and the unchanged controlled proposal rule. An exact speedup requires identical outputs across the two methods and both corresponding ordinary controls. When outputs differ, inspect throughput, the number of identical sequences and the scored outcomes. On one GPU, divide all elapsed seconds by all emitted tokens and multiply by 1,000 to obtain GPU-seconds per 1,000 tokens. Divide all elapsed seconds by the number of correct answers to obtain GPU-seconds per correct answer. Wrong and unfinished attempts still consume time. A zero count of correct answers leaves that ratio undefined.

The 95% intervals use 10,000 paired resamples of prompts within benchmark or length group. Each draw keeps both repeats. Four questions give only one item per length group, so the four-question run reports point estimates. The panels measure development performance. A final test needs fresh prompts.

### Measure the effect of engine order

1. For a comparison on one physical GPU, add `--mirrored` before the profile. Each native engine starts a fresh process, warms up and handles the same questions in each half. The second half reverses both engine and question order. Between halves, the controlled decoder measures each question twice. The second repeat reverses the order of the controlled methods for each question.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine 8 "$panel" "$kernel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspark 8 "$panel"
```

2. Check `schedule.tsv` and the recorded intervals in `scored.json`. For DSpine, the first half runs ordinary SGLang and then SGLang with DSpine. The second half runs DSpine first. Scoring requires both halves to use the same GPU, software versions, inputs and allocation. A missing or overlapping interval invalidates the comparison.
3. In `order.csv`, check how many sequences agree in each direction. Divide reference time by method time to compare latency. The column `ratio_shift_pct` measures how much that ratio changes in the second half relative to the first. Compare throughput separately when output lengths differ. Both engine order and the order of the questions change, so a shift measures sensitivity to the schedule. The two repeats share each question and contribute one pair to resampling.

## Does the ranking change transfer to new conversations?

The 30 development prompts helped select a score divisor of two. We now freeze the rule and test it on 64 additional conversations from our local Qwen validation split. The primary comparison uses DSpine with 31 candidates. DSpark at depth eleven tests transfer. Both comparisons use the same model weights and candidate scores at any shared prefix. The two search rules differ only in the divisor applied before normalization.

The input check traces each retained turn to its generation export. The final splits share 27 of 55 exports. The splits share zero conversation IDs, group IDs, turn IDs or identical prompt token sequences. The sampler excludes groups from the earlier 128 selection windows and 256 additional windows. It also excludes identical token inputs from the previous development panel, including its two warmup prompts. The sampler ranks groups by a fixed hash and takes one eligible turn per group. Prompts contain at most 1,024 tokens. The code checks the two recorded sample digests before inference. This screen measures exact overlap. Similar wording and the released drafters' original training data remain sources of uncertainty.

Each CPU run generates fresh greedy answers with frozen Qwen3-8B, up to 128 tokens. The recorder keeps the intermediate states that Qwen produced as it chose each token. At each visited prefix the drafter receives only its history and the current token. We then compare the proposed branches with the recorded continuation. Each rule advances by its own number of matching tokens plus a Qwen correction or bonus when room remains. The first output token comes from prompt processing. The count measures the subsequent verification calls that each path would need on that fixed answer.

1. From a verified release, submit the two halves of the fixed sample. Each half uses 16 CPU threads.
2. After both jobs finish, run the paired summary. For a restarted job, replace the zero after the job ID with its restart count.

```bash
a=$(sbatch --parsable --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch 0)
b=$(sbatch --parsable --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch 1)
sbatch --dependency="afterok:$a:$b" --kill-on-invalid-dep=yes --time=00:35:00 \
    --cpus-per-task=4 --mem=20G --output="$study/logs/%x-%j.log" \
    training/reuse/ranking_probe.sbatch score "$a-0" "$b-0"
```

The summary reports the relative drop in total checks and its paired 95% interval from 10,000 draws of whole conversations. A positive value means fewer checks with a divisor of two. The shortlist path follows the highest scoring successor at each position. The 15-candidate arms describe sensitivity to tree size. A speed claim requires timed generation on the same GPU against the native drafter and ordinary Qwen.

### Check the same ranking rule with our own drafter

1. Set `weights` to the original Compact `last.pt` checkpoint at step 2,304. The runner checks the file digest before inference.
2. From the verified release directory, run the 64 prompts on one CPU node.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch compact "$weights"
```

3. In `complete.json`, compare `31-t1` with `31-t2` to test score scaling. The first rule uses the original scores. The second divides them by two. The development result favors the original scores for Compact. We test that prediction on full trajectories through the same 128-token limit.
4. Compare `31-copy` and `31-branch` with `31-t1`. Each method keeps 31 positions. The first copies a continuation after the committed prefix. The second can also match a phrase that ends along a predicted branch. Both use the unscaled scores.
5. Before comparing individual answers across drafters, check the prompt and answer digests in `progress.jsonl`. Each CPU run generates its own greedy Qwen continuation. Report any divergence and keep the comparisons within each run separate.

The baseline chain proposes seven tokens. Each side path in the original tree departs from the greedy chain once. The path then follows the highest scoring successors. The new search ranks entire paths and allows several choices along each path. The comparisons at width 15 isolate the search rule. The unscaled trees at widths 15 and 31 isolate the number of candidates.

## Can DSpine use positions beyond its original fifteen?

DSpine gives each new query access to earlier positions. Extending this causal mask leaves the first fifteen queries with the same visible inputs. The larger matrix operations can still change their rounded scores. We record agreement of the entire candidate list, the transition scores and the greedy path at each start.

1. Set `transfer` to the directory containing the verified twenty extra Qwen responses. Submit both CPU runs from the verified release directory.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/spine_depth.sbatch
sbatch --output="$study/logs/%x-%j.log" training/reuse/spine_depth.sbatch --transfer "$transfer"
```

2. In each job's `paths.jsonl`, read the four counts in order. The original forward pass predicts fifteen tokens. The longer pass predicts 31. The final three counts use that same longer pass and permit depths of 15, 23 and 31. Compare the first two counts to measure changes in the original positions. Compare the last three to isolate the value of the extra positions. Each tree keeps 31 candidate nodes. The single path serves as a separate control.
3. For every policy, start at the first generated token and advance through the fixed Qwen answer. Each step counts consecutive matching predictions and the next token Qwen supplies, subject to the end of the answer. Check the number of visits and the fraction of shared starts that gain or lose tokens. The oracle grants a perfect extension after a full match and chooses its length using the future answer. Its bound applies when every other original step stays fixed. Redistributing a fixed tree can also change shorter matches.

The 30 prompts came from earlier development work. Ten answers came from the A6000 run and twenty from a CPU reference. These counts describe fixed answers. A speed comparison needs timed generation against native DSpine, ordinary Qwen and the controlled 15-position drafter on the same physical GPU.

### Time actual 15, 23 and 31 position drafts

1. Run the controlled comparison on one A6000, L40 or L40S. Use the same eight development questions that motivated the depth study.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch depth 8 "$panel"
```

2. Compare the separate 15, 23 and 31 position passes with the 31 position pass truncated to 15 or 23 predictions. Each tree supplies 31 candidates. The one-path control uses the original 15 proposals. All methods use one fused Qwen verifier. The warmup compares the fused and original caches, logits and hidden states. For each number of computed positions it checks the full transition grid before truncation and audits each search against the reference implementation.
3. Include native DSpine and ordinary SGLang in a mirrored comparison. Use the same frozen prompts, kernel and release for both engines. The scorer checks the actual answers for every repeat before labeling a timing ratio as an exact speedup.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-depth 8 "$panel" "$kernel"
```

4. Read the tree names from left to right. The prefix `graph-tree-best31` gives the number of candidates. The suffix `d23` computes 23 predictions. The suffix `d31-first23` computes 31 and permits paths through position 23. The suffix `t20` divides scores by two. For the main comparison, keep the original scores and use the 15-position tree as the reference. Also report the chain, serial Qwen and native controls with their own complete request times.

### Compare reuse and depth across the three drafters

1. From the verified release, point `math` at the controlled run on the first eight questions. The runner checks the input and timing hashes before using its 1,911 generated tokens. Run one job for those answers and two for the alternating halves of the 64 conversations.

```bash
math="$study/native-runs/a357127bd1ce73ac86a7b3aaa772e6e090876150/L40S-14391272-0"
for part in math even odd; do
    sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch transfer "$part" "$math"
done
```

2. In each output directory, verify `complete.json` against `inputs.json` and `progress.jsonl`. Check `same_answers` before pairing results with earlier work. The replay recovers Qwen features for the saved math answers with a causal forward pass on CPU. For the 64 conversations, Qwen generates fresh greedy answers one token at a time.
3. Within each drafter, compare each rule with the unscaled 31-candidate tree. The `suffix` and `branch` rules query earlier text at the current position and along the first four ranked paths, respectively. The `frontier` rule waits for a path that reaches the final prediction. If its last three or more tokens occurred earlier, the rule can append up to four previously observed tokens. Every copied token displaces one lower-ranked node. All variants keep 31 candidates.
4. Within `dspine-long`, compare depths 15, 23 and 31 for each score divisor using the same 31-position computation. Use `dspine/original` to check the effect of computing a shorter draft. Each policy follows its own sequence of verification calls. The counts exclude lookup, drafting and verification time.

5. Set `math_run`, `even_run` and `odd_run` to the three replay directories. Export the check counts and paired comparisons.

```bash
python3 -m training.reuse.transfer_summary "$math_run"
python3 -m training.reuse.transfer_summary --contrasts "$math_run"
python3 -m training.reuse.transfer_summary "$even_run" "$odd_run"
python3 -m training.reuse.transfer_summary --contrasts "$even_run" "$odd_run"
```

The exporter checks the prompt and answer hashes, token counts, stop flags and order against the earlier experiments. It verifies every advance of the five previously measured conversation controls. For each contrast, it divides the total number of new calls by the number in the control. A positive saving means that the change removes calls. Each of the 10,000 draws keeps the compared methods together for a given answer. The math comparison resamples within question-length quartiles. The conversation comparison resamples the 64 groups.

### Rank paths when the next token can fall outside the shortlist

Each position offers 16 tokens. Normalizing that row assigns all the probability to those tokens. Qwen can also choose a token outside the list. We test whether allowing some of the probability to leave the tree changes how many calls Qwen needs.

Every tree uses 31 candidates. We add the log weights along a path and expand the largest remaining weight. The original rule uses log probabilities. The half-score control divides the scores by two before normalization. The fixed rule subtracts 0.25 from each log probability after normalization. A path of length $d$ then receives its original probability times $\exp(-0.25d)$. This change preserves the order of paths at equal depth.

The confidence rule subtracts $0.02+0.30\sqrt{1-p}$, where $p$ is the largest probability in the current row. The subtraction grows when the leading candidate looks less certain. Both discounts represent hypotheses about the reliability of a longer path. We chose the coefficients after inspecting the first ten mixed answers. Only greedy Qwen can confirm a proposed token.

1. From a verified source directory, set `study` to the experiment root and submit the CPU replays.

```bash
math="$study/native-runs/a357127bd1ce73ac86a7b3aaa772e6e090876150/L40S-14391272-0"
for part in math even odd
do
    sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch discount "$part" "$math"
done
```

2. Check the ordered prompt and answer hashes against the earlier transfer study. Each policy visits the positions that its own previous proposals reach.
3. Compare each tree with the original scores and the greedy chain at the same depth. Use the DSpine pass at depth 15 for the initial test. Look for transfer to DSpine at depths 23 and 31, DSpark at depth 11 and Compact at depth seven. Use separate counts for the eight complete arithmetic answers and the 64 conversations with a 128-token cap.

The replay measures verification calls on fixed answers. For a speed comparison, time full requests alongside ordinary Qwen, each drafter's native implementation and its chain and original tree in the same verifier.

### Verify the paths before comparing score adjustments

1. Set `math_run`, `even` and `odd` to the three output directories from the discount experiment.
2. From the repository root, export each set of counts. Add `--contrasts` for the paired estimates.

```bash
python3 -m training.reuse.transfer_summary --ranking "$math_run"
python3 -m training.reuse.transfer_summary --ranking "$even" "$odd"
```

3. Inspect the paired changes at each depth. The checks include the original 31-candidate trees for all three drafters. At depth 31 they also include the DSpine tree with halved scores. Each sequence of advances must match the earlier replay on the same answers. At depth 23 the arithmetic control must match job 14392481.
4. Keep each question intact when estimating uncertainty. For arithmetic we sample two questions with replacement from each length quartile. For the 64 conversations we sample the groups with replacement. The export reports the central 95% interval from 10,000 draws. We treat the multiple comparisons as exploratory.

### Locate a change in one DSpark trajectory

For the two conversation runs 14393324 and 14393325, the strict ranking check above reports a changed reference. The following analysis preserves the discrepancy. Each estimate compares two methods from the same ranking run.

1. Set `early_even`, `early_odd`, `late_even` and `late_odd` to jobs 14392263, 14392264, 14393324 and 14393325, respectively. From the repository root, verify the four receipts and inspect the first difference on each changed trajectory.

```bash
runs=("$early_even" "$early_odd" "$late_even" "$late_odd")
python3 -m training.reuse.mixed_ranking --view differences "${runs[@]}"
python3 -m training.reuse.mixed_ranking --view counts "${runs[@]}"
python3 -m training.reuse.mixed_ranking --view changes "${runs[@]}"
```

2. Check conversation 21 at call 25. The earlier DSpark tree advances four tokens. The later one advances three tokens and then one. Both paths reach the same position. The analysis verifies every other advance of all five shared controls. The change file includes the 64-conversation comparison and a second analysis that removes conversation 21 from both methods.
3. To test how the order of visiting positions affects the draft, use the following CPU jobs in a staged release. The first reproduces the two cache schedules up to the divergent prefix. It also changes the previous cache boundary by one token. The next two use a single new computation at every prefix. At a given prefix, all rules see the same candidate IDs and scores.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch history-steps "$early_even" "$late_even"
sbatch --output="$study/logs/%x-%j.log" --time=03:30:00 training/reuse/ranking_probe.sbatch spark-table even "$early_even" "$late_even"
sbatch --output="$study/logs/%x-%j.log" --time=03:30:00 training/reuse/ranking_probe.sbatch spark-table odd "$early_odd" "$late_odd"
```

4. In `history.csv`, inspect the cached values, token rankings and selected paths at the disputed position. In each `progress.jsonl`, follow the recorded advances separately for each policy. Position zero follows the first generated token. The last possible start precedes the final token. Each new answer begins with a fresh draft cache.

5. Set `shared_even` and `shared_odd` to jobs 14393680 and 14393682. Compare every route with the corresponding original study. Each `same_` field checks every advance for a method on a given answer.

```bash
python3 -m training.reuse.spark_comparison "${runs[@]}" "$shared_even" "$shared_odd"
python3 -m training.reuse.spark_comparison --paired "${runs[@]}" "$shared_even" "$shared_odd"
```

The last four call counts use the true answer to determine the best possible choice. The `best_one` column selects one tree policy for the entire answer. The `ranking`, `lookup` and `either` columns allow a new choice on every call using the specified family of trees. Each step consumes all confirmed tokens. Starting at the final position, compute one plus the smallest remaining count among the possible next positions. Repeat backwards to the first position.

### Bound the benefit of choosing a path differently

1. Point `first_grid`, `extra_grid`, `first_depth` and `extra_depth` to the outputs of jobs 14371827, 14371828, 14373438 and 14373439.
2. From the repository root, run the following commands on a CPU. Both commands verify the archived score tables and write CSV data to standard output.

```bash
grids=("$first_grid" "$extra_grid" "$first_depth" "$extra_depth")
python3 -m training.reuse.ranking_bounds "${grids[@]}"
python3 -m training.reuse.calibration "${grids[@]}"
```

3. Compare `original`, `half`, `fixed` and `confidence` with the chain on each answer. Each policy uses its own sequence of checks. The calibration command fits the earlier score adjustments on ten prompts and measures their transfer to the other twenty.

The remaining columns of the first command give optimistic bounds. For an answer with $n$ positions left after prefill, let $C(n)=0$. At offset $i$, let $A_i$ contain the possible advances in one check. Compute $C(i)=1+\min_{a\in A_i}C(i+a)$ in descending order. Each advance includes the verified matches and one more Qwen token when room remains.

- In `choose_two`, the choices at each offset come from the original and half-score trees. In `choose_four` we also allow both discounts.
- In `stop_half` the decoder may end a check after any positive number of tokens through the actual advance of the half-score tree.
- In `longest_shortlist` the decoder takes every consecutive correct token present among the 16 candidates until the first missing one. In `choose_shortlist` it may also stop earlier.
- In `perfect_depth` every check reaches the maximum possible depth until the end of the answer.

All six bounds use future information or assume perfect proposals. They measure the opportunity available on these trajectories. Only the four score rules and the chain use predictions available during decoding.

### Verify two requests on separate attention histories

Each request owns its prompt, ordered keys and values, proposal tree and accepted tokens. We prefill each prompt separately. At each subsequent call, we concatenate rows for the Qwen matrix products. We split those rows before applying attention to the two histories. The separate control follows exactly the same order of proposals and host decisions, and runs each verification on its own.

The first pair comes from the eight GSM8K development questions. The original DSpine chain proposes 15 tokens. The three trees use 31 candidates at depths 15, 23 and 31. Two more versions build 63 candidates at depth 31. Both keep the first 31 candidates while the two requests are active. After one terminates, the clipped version still keeps 31. The expanded version uses all 63. The extra comparison with the original 31-candidate implementation measures the work of constructing the larger tree.

1. Set `study` to the experiment root. For a short check use a cap of 32. For a longer check use 512.

```bash
math="$study/native-runs/a357127bd1ce73ac86a7b3aaa772e6e090876150/L40S-14391272-0"
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch pair "$math" 512
```

2. Check each answer against ordinary Transformers and serial Qwen. Compare the outputs and advances of each joint execution against the separate control.
3. Verify the number of Qwen calls after prefill. Separate verification uses the sum of both request counts. Joint verification uses the larger of the two counts. A request that ends at prefill takes zero calls.

The CPU test checks the recorded paths and termination. Speed, GPU time and the released SGLang plugin require separate GPU measurements.

### Time additional DSpine candidates at fixed depth

The [eight-question replay](../../measurements/results/qwen3-draft-reuse/math-depth-routes-14392481.csv) motivates a comparison at depths 23 and 31. At depth 31 the wider tree reduced the number of calls from 121 to 110. Equal prefill times would let a 63-candidate call cost up to 10% more than a 31-candidate call before losing that gain. At depth 23 the corresponding allowance is 3.39%.

The primary exploratory comparison for width holds depth 31 fixed and compares 63 candidates against 31. The 47-candidate tree tests an intermediate point. The depth-23 pair tests how the benefit of width depends on depth. These comparisons are secondary to the registered depth-23 versus depth-15 test on the remaining 24 questions. Run the eight-question screen and the mixed prompts first. Measure total GPU-seconds per correct answer on arithmetic and per 1,000 output tokens on the mixed prompts. Keep both repeats of a question together in the paired bootstrap.

1. From a checked release, compile the search, attention and matrix kernels on a CPU node with the first command. Check both architectures in the job log.
2. With the frozen math panel and the verified SGLang wheel, run the controlled and native comparisons. Change `8` to `30` for the mixed prompts. Each GPU allocation times all its controls.
3. In the output directory, inspect `controlled/checks.json`. The validation compares each row of the wider trees to serial Qwen at two prefix lengths. It also verifies the first query after committing a branch. The scorer requires identical raw scores within each depth on the warmup prompts, nested paths and the same tokens as serial Qwen during controlled generation.
4. In `comparisons.csv`, compare each wider tree with its own 31-candidate tree, the released chain in the same decoder, native DSpine and the corresponding ordinary generations. Check both the exact output agreement and the fraction of naturally completed correct answers before interpreting the speed ratios.

```bash
sbatch training/reuse/compile_ordered.sbatch --projections
sbatch training/reuse/native.sbatch width 8 "$panel"
sbatch training/reuse/native.sbatch --mirrored dspine-width 8 "$panel" "$kernel"
```

Each ranked token occupies a verification row. Qwen also needs one row for the current token. Trees with 47 and 63 candidates therefore require 48 and 64 rows. The larger projection tile keeps the same reduction order along each dot product. A 64-bit integer records each candidate's ancestors. Bits 0 through 62 identify the nodes, and the sign bit stays clear. The attention kernel reads keys in sequence order along the selected path. Candidate rows from other branches remain invisible.

### Choose the next DSpine depth from the previous advance

A short proposal can return 15 matches and one Qwen token. Begin at depth 15. When the last check advances at least 16 tokens, use 23 positions for the next proposal. Otherwise use 15. Both computations share the same stored history. Every tree gives Qwen 31 candidate nodes.

1. Set `math` to the recorded L40S directory described above. Set `additional` to the directory with the twenty recorded CPU answers from job 14371660.
2. From the verified release, run the three CPU replays.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch routes math "$math"
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch routes first "$study"
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch routes additional "$additional"
```

3. Compare `adaptive` with `d15-w31` and `d23-w31` in `paths.jsonl`. Count every advance as one Qwen call after prefill. For the adaptive rule, count every nonterminal advance of at least 16 as one subsequent long proposal. Its first proposal always uses 15 positions.
4. Within each fixed depth, compare 15, 31, 47 and 63 candidates. The larger trees use the same ranking and supply the same first 31 paths at every start. Each candidate count follows its own sequence through the answer. The adaptive rule runs independently with one cache. The 47- and 63-candidate replays estimate call counts. A GPU implementation needs separate checks of memory layout, token agreement and time.

### Summarize the replay of adaptive depth and wider trees

1. Pass the arithmetic folder on its own to `python3 -m training.reuse.route_summary "$math"`. For the 30 mixed prompts, run `python3 -m training.reuse.route_summary "$first" "$additional"`. Add `--contrasts` to obtain paired changes in verification calls.
2. Inspect the reported agreement of the 15-position and 31-position trajectories with the earlier CPU runs. The exporter verifies each prompt and answer against the ordered inputs from jobs 14390049, 14390050 and 14392260. It checks every step against the verified count and the proposal length. A change in a control trajectory identifies a numerical or implementation difference to investigate.
3. Count the short passes, long passes and switches on the adaptive path. At constant prefill cost, `break_even_cost_ratio` equals the reference call count divided by the new call count. For example, a ratio of 1.05 allows a 5% increase in mean round time before the saved calls cease to help. Check this estimate against the measured GPU times for both fixed depths.
4. Interpret the intervals as exploratory. The exporter draws 10,000 paired samples within each question length quartile or each source of mixed prompts. It keeps all methods together on each draw.

## Measure when a longer proposal helps

1. From the staged source directory, submit the controlled comparison on the 30 conversation prompts. Use the same selection file and wheel as in the fixed depth study.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch adaptive 30 "$panel"
```

2. After the controlled comparison and the native eight-question check pass, submit the paired engine comparison.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-adaptive 30 "$panel" "$kernel"
```

3. For the eight complete math answers, repeat both commands with a count of `8`. Compare ordinary Transformers, serial Qwen, the released chain, the fixed trees and the adaptive tree within the allocation. The paired engine run adds ordinary SGLang and native DSpine. Check each engine against its own ordinary answers.
4. Inspect the recorded `advances` and `depths`. The adaptive tree starts at 15 positions. After Qwen advances at least 16 tokens in one round, the next proposal computes 23 positions. Every smaller advance selects 15. Both shapes share the same verified history and use 31 candidates. Before timing, the run forces switches and compares every proposal with a control that copies the verified history explicitly. A second check starts with a shorter prompt to expose any reuse of stale entries.
5. Compare elapsed time and calls with both fixed depths on the same answers. A reduction in calls can coincide with a slower round. Count the initial proposal and every switch when interpreting the time difference.

## Reduce the time Qwen spends verifying a proposal

Grouping the query, key and value projections lets the GPU compute all three in one launch. The same operation groups the gate and up projections in each feed-forward layer. Each weight stays at its original address. The grouped kernel keeps the original matrix tiles and the order of the partial sums. The second change combines query and key normalization, rotary position encoding and cache writes. It preserves the separate BF16 rounding of each product.

1. To check compilation without a GPU, run `python3 -m training.reuse.check_projection` in the baseline environment on an allocated CPU node. The test compiles the kernels for SM86 and SM89.
2. From a verified release, run `sbatch --output="$study/logs/%x-%j.log" training/reuse/verify_latency.sbatch`. The script requests an A6000, L40 or L40S. It compares the original decoder, grouped projections and grouped projections with the combined cache operation.
3. In the allocation's folder under `$study/verification/$REUSE_COMMIT`, inspect `checks.json` and `complete.json`. The checks cover the first and last layer projections. For two warmup prompts, the runner compares whole token sequences and verification decisions. On six prompts selected by length, it compares logits, all hidden states and the cache entries that Qwen writes.

The timing experiment replays a single Qwen call with the same prompt history and proposed tokens. Each of six method orders measures five replays per variant. The reported median describes the cost of checking one ordinary token, a 15-token proposal or a tree of 31 candidates. These measurements omit the prompt, draft generation and the decision about which tokens to keep. Include all three costs when comparing complete requests.

### Isolate each verifier change in a complete request

1. From the verified release directory, run `sbatch --output="$study/logs/%x-%j.log" training/reuse/verify_latency.sbatch --requests`.
2. In `totals.csv`, compare ordinary Qwen, the original DSpine chain and the two ways to rank 31 branches. Each method runs with the original verifier, grouped projections, the combined cache operation and both changes together. The cache operation combines normalization, rotation and storage. Its independent test computes the value projection before the combined operation.
3. In `comparisons.csv`, read each pair within the same proposal rule. Each timing includes the prompt, draft, verification, token selection and cache updates. The runner interleaves the 16 combinations for each prompt. The second repeat reverses the prompt and method orders. The script checks that every method returns the same tokens. It also checks that changing only the verifier preserves the number and outcome of each verification round.

Each of the ten development sources contributes one prompt. The limit is 128 tokens. The two repeats count as one observation per prompt. The last two columns recompute the change in GPU time per token after removing each source in turn. The range describes sensitivity to the sources in this sample. The native comparison uses a separate run with SGLang.

## Verify two requests together

Qwen reads the same weight matrices for both requests. Joining rows lets one matrix multiplication handle both sets of tokens. Each request keeps its own attention history, positions and draft state. The two requests arrive together. The controlled decoder reads their prompts in sequence. The timer ends after both answers finish. The measurement includes both prompt passes, the drafts, verification, decisions and cache updates. The inputs arrive as token IDs. Each process warms up before timing. Model loading, graph capture, tokenization and scoring fall outside the timer.

1. From the release directory, check both requests on a CPU node. Set `answers` to the verified L40S run from job 14391272. The CPU check uses the first two question IDs and a 512-token limit.

```bash
answers="$study/native-runs/a357127bd1ce73ac86a7b3aaa772e6e090876150/L40S-14391272-0"
sbatch --output="$study/logs/%x-%j.log" --mem=72G --time=04:30:00 training/reuse/ranking_probe.sbatch pair "$answers" 512
```

2. For the first eight GSM8K development questions, run the comparison on one A6000, L40 or L40S. Use the same frozen panel and kernel wheel as the single-request comparison. The shorter command measures all controls in one process. The second command adds two independent SGLang processes per native method. The native order reverses around the controlled timings.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --pairs width 8 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --pairs --mirrored dspine-width 8 "$panel" "$kernel"
```

3. Before interpreting a timing, check the arithmetic records in `scored.json`. The test compares logits, intermediate states and every new cache entry across 196 rows. The prefix lengths are 63 and 511 tokens for one pair of tests and 2,047 and 64 tokens for another. The test also overwrites the cache entries before replay to expose missed writes. The CPU implementation uses ordinary PyTorch arithmetic. Its token sequences can change with the number of rows in a matrix.
4. In `comparisons.csv`, check `joint/depth31` against `separate/depth31` first. Both paths advance two requests in the same loop. Separate verification reads the Qwen weights once for each active request. Joint verification shares that work while both requests remain active. Check `same_advances` and `identical_answers` for every pair. A change in either quantity complicates attribution. The successive control finishes one request before beginning the next with the original single-request kernels.
5. Compare both methods with ordinary serial Qwen, the released DSpine chain, ordinary Transformers and the native SGLang controls. Read `joint/expand` against `joint/clipped` to isolate the effect of using 63 candidates once the other answer finishes. Both methods construct the larger proposal on each call. During overlap, both verify 31 candidates per request.
6. In `groups.csv`, count each elapsed duration once. Both answers contribute tokens and grades. Divide total elapsed time by all generated tokens or all correct answers. An empty cost per correct answer means the method got zero answers right. Repeats reverse the order of the four pairs and the order of the methods within each pair. The throughput ratio compares tokens per second even when the requests produce different answers. The `exact_output_speedup` column gives the ratio of elapsed times only when every paired token sequence matches in both repeats. Otherwise the field stays empty. The two sensitivity columns give the smallest and largest throughput ratios after omitting both repeats of one pair at a time. These limits describe dependence on the four pairs. A count of `24` selects the remaining development questions.

7. To verify the original output and publish the corrected field names, run the following command in the analysis environment. Supply the recorded allocation directory, the verified local Qwen tokenizer and an unused output directory.

```bash
python3 -m training.reuse.paired_export --folder "$allocation" --root "$root" --study "$panel" --tokenizer "$tokenizer" --out "$new_dir"
```

The exporter verifies the input questions, hardware identities and both repeats. It regrades every completion. For the first paired release at `daacc9b`, it reconstructs the original headers and checks every saved value. Each exported table uses the new names. The original files stay in place.

### Separate completion times from the rate for a pair

The first paired release (`daacc9b`) records elapsed time for a whole pair. The follow-up keeps the same command and primary timing. Each method that exposes two completion times gets a second pass with one clock reading at each completion. The order of those passes reverses on the second repeat. Every duration begins when the timed method receives the two tokenized prompts.

1. In `groups.csv`, read `latency_a` and `latency_b` with the `endpoint` column. For `host_tokens`, the decoder has the complete answer on the CPU. For `single_return`, the earlier one-request decoder has returned the answer. For `batch_return`, Transformers or SGLang has returned both answers together. A synchronous batch exposes a single return time. The two equal values describe that interface. The engine may finish its internal calculations for one answer earlier.
2. For the extra timed passes, check the two delivered lengths and grades alongside the primary results. The observation records when the first answer finishes even when the second answer reaches the length limit. Subtract `mean_first_ready_s` from `mean_both_ready_s` to find the average gap between completions.
3. In `totals.csv`, inspect `tracked_same_groups`. The time ratio divides elapsed time with completion clocks by the original elapsed time. Reporting the ratio requires identical sequences and counters across both passes in every group. Run variation and the cost of collecting the extra times both affect this ratio. The primary throughput and cost calculations use the original timing pass only.

### Start a new answer when one of two requests finishes

The fixed schedule waits for both answers before reading the next two prompts. The refill schedule starts the oldest waiting request as soon as a slot opens. Every request arrives at time zero. A slot holds the confirmed tokens, draft state and attention cache for one answer. The new prompt uses the same GPU and can delay the ongoing answer. A lower count of shared verification calls can coincide with a longer wait for some requests.

1. From the release directory, test the two schedules on the eight arithmetic questions. Set `answers`, `panel` and `kernel` as in the paired comparison. The CPU check uses 16 threads, a 512-token limit and ordinary Qwen generation for each question. For each of seven decoding methods, it saves a trace for each schedule.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=03:15:00 training/reuse/ranking_probe.sbatch stream "$answers"
```

2. After the CPU check, run the controlled comparison on one A6000, L40 or L40S. The first GPU command tests both schedules in the same process. The other two commands also run ordinary SGLang and native DSpine on the same device. Each native method runs once before and once after the controlled measurements, with the order reversed on the second pass. The arithmetic panel allows 2,048 tokens per answer. The mixed panel stops at 128 and carries no answer grades.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=01:15:00 training/reuse/native.sbatch --queue width 8 "$panel"
sbatch --output="$study/logs/%x-%j.log" --time=02:25:00 training/reuse/native.sbatch --queue --mirrored dspine-width 8 "$panel" "$kernel"
sbatch --output="$study/logs/%x-%j.log" --time=03:05:00 training/reuse/native.sbatch --queue --mirrored dspine-width 30 "$panel" "$kernel"
```

3. In `comparisons.csv`, compare `refill/depth31` with `pairs/depth31` to test scheduling at a fixed proposal size. Check ordinary Qwen, the released DSpine chain and the two native processes alongside each result. Separate the change from sharing two calls in the earlier paired experiment. To test whether a single active request benefits from 63 candidates, compare `expand` and `clipped` within the same schedule. Both construct 63 candidates. Both verify 31 while two requests are active. Only `expand` verifies all 63 while one request is active.
4. In `queues.csv`, count one elapsed duration per queue. Each method processes the original and reversed question order twice. Method positions reverse between repeats within each direction. The four queues measure repeatability and order dependence on the same questions. Divide their combined duration by the total number of generated tokens for GPU-seconds per token. For arithmetic, divide that same duration by all correct answers for GPU-seconds per correct answer. Include time spent on wrong and incomplete answers. The field `exact_output_speedup` requires identical generated tokens for every matched request. The throughput ratio uses the token count for each method.
5. In `answers.csv`, compare each request’s time from arrival until the host observes its complete answer. The controlled decoder returns individual answers to host memory (`host_tokens`). The synchronous Transformers call exposes each pair together (`pair_return`). SGLang accepts the full queue with at most two active requests and exposes all answers together (`queue_return`). The last two clocks measure when the interface returns. Internal completion times for those engines remain unknown. Use total queue time to compare throughput across engines.
6. In the analysis environment, supply the private timing directory and the frozen tokenizer. The following command checks the weights’ revision identifiers, stopping tokens, questions, warmup prompts and allocation records. It recomputes every grade and elapsed-time ratio, compares the four tables with the saved values, and exports a fifth file named `admission.csv`.

```bash
python3 -m training.reuse.stream_export --folder "$allocation" --root "$root" --study "$panel" --tokenizer "$tokenizer" --out "$new_dir"
```

Each row of `admission.csv` pairs one question across the two schedules. The `same_output` column compares token sequences. The `same_decisions` column compares the candidate count, accepted count, advance and reuse flag at every step. Equal counters can accompany different tokens. The start columns count completed verification calls when each prompt enters a slot. The finish columns measure seconds since the entire queue arrived. Compare the number of requests finishing later with the total time saved. A higher rate for the entire queue can accompany a longer wait for an individual request.

### Reconstruct the CPU queue from the generated answers

1. From the repository root, point `run` at the directory for job 14393625. Use the tokenizer from the frozen Qwen weights. Set `panel` to the directory containing the arithmetic question selection in `panel.json`.
2. With the private responses and training inputs mounted, run the two exports.

```bash
args=(--folder "$run" --root "$root" --study "$panel" --tokenizer "$tokenizer")
python3 -m training.reuse.stream_cpu "${args[@]}"
python3 -m training.reuse.stream_cpu "${args[@]}" --answers
```

3. Check the ordinary Qwen response for each question. Each `first_difference` starts at one and takes the value zero for matching responses. A matching grade can accompany different tokens.
4. For each policy, compare the fixed pairs and refill schedules. The `start` and `finish` fields count completed verification calls since the start of the queue. Each row in the answer export covers a single request. At the queue level, a call shared by two requests contributes twice to `checks` and once to `calls`. The CPU records omit durations. Use the GPU timing export to compare costs.

### Reconstruct up to four active requests

1. For job 14393770, set `run` to the directory with the original `records.jsonl`, `checks.json`, `inputs.json` and `complete.json`. Use the same arithmetic panel and frozen tokenizer.
2. Run each export. Each command verifies the recorded checksums, model revisions, prompts, method order and stop rules. Each command also grades all 72 responses, including ordinary Qwen.

```bash
args=(--folder "$run" --root "$root" --study "$panel" --tokenizer "$tokenizer")
python3 -m training.reuse.slot_cpu "${args[@]}" --view totals
python3 -m training.reuse.slot_cpu "${args[@]}" --view answers
python3 -m training.reuse.slot_cpu "${args[@]}" --view checks
```

3. In the totals, multiply each `active_k` count by its number of active requests. Sum the products to recover the number of individual checks. Sum the original counts to recover the number of Qwen calls. Each active request uses one row for its last confirmed token and one for each candidate.
4. In the answers, compare each response with ordinary generation. A zero in `first_difference` means that all tokens matched. In the checks, compare individual and joint verification at the same prefixes. Each row records agreement on the hidden states, final scores, selected tokens and attention cache.

The three files under `measurements/results/qwen3-draft-reuse` that contain `14393770` in their names come from those exports. All nine methods returned eight correct numerical answers. Four of eight response sequences changed between two and four slots at 15 candidates. Both configurations used 164 drafts and 2,624 rows, with 89 and 51 joint calls. Only two questions followed identical sequences of accepted lengths and token counts across the two schedules.

To measure the effect of using idle rows, compare `four15` with `four_expand`. Both schedules produced identical tokens and followed the same steps through call 32. For the remaining 395 tokens, the fixed tree used 19 calls and 576 rows. The wider tree used 15 calls and 960 rows. In that interval, a shorter elapsed time requires an average expanded step below 19/15 of the fixed step. Compare total queue time separately. The CPU check measures work and leaves elapsed time for the GPU test.

On the 260 controlled row comparisons, the joint and separate CPU calculations chose the same token 258 times. Both disagreements occurred when two trees used 32 rows each. Keep the row comparisons separate from the answer grades.

### Compare one, two and four active requests on the same GPU

1. In the pinned release directory, set `panel` to the arithmetic panel and `kernel` to the verified SGLang wheel directory. After the CPU test completes, run the controlled comparison. Use an A6000, L40 or L40S. The arithmetic panel allows 2,048 output tokens per question.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=01:15:00 training/reuse/native.sbatch --slots width 8 "$panel"
```

2. After the controlled timing and the native SGLang check succeed, run both native comparisons. Each allocation repeats the controls on the same card as ordinary SGLang and native DSpine. Both engines admit up to four requests. Each allocation runs the methods in both input orders, then reverses the method sequence within each order. The mixed prompts allow up to 128 generated tokens.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=02:25:00 training/reuse/native.sbatch --slots --mirrored dspine-width 8 "$panel" "$kernel"
sbatch --output="$study/logs/%x-%j.log" --time=03:05:00 training/reuse/native.sbatch --slots --mirrored dspine-width 30 "$panel" "$kernel"
```

3. Before interpreting a timing, verify the GPU identity, numerical checks and warmup records. The verifier captures 71 layouts for four attention caches. Each layout specifies the active caches, their widths and whether the candidates form a tree. The run checks all 2,592 output rows against isolated calls. A separate check covers 260 decisions on the five CPU layouts using the GPU warmup prompts and prefix lengths. The run requires identical intermediate states, scores, decisions and cache writes.
4. With the private results and frozen data mounted, export the arithmetic or mixed comparisons. Supply an unused output directory. The exporter reads the raw answers and reconstructs the work, grades, elapsed times and reported tables.

```bash
python3 -m training.reuse.stream_export --folder "$allocation" --root "$root" --study "$panel" --tokenizer "$tokenizer" --out "$new_dir"
```

5. In `comparisons.csv`, compare each method with ordinary generation and the released DSpine chain. In the mirrored measurements, also check both native engines. The `exact_output_speedup` field requires identical tokens. Each throughput ratio uses the actual output lengths. Each arithmetic cost includes the duration of every attempt. The mixed panel has no answer grades.
6. In `allocations.csv`, compare `four15` with `two15` to vary the number of active requests at a fixed width. Compare `two15` with `two31` to vary the width at fixed concurrency. Compare `four_expand` with `four15` to isolate the use of spare rows. These methods all rank 63 candidates before retaining a prefix. Each response time starts when the full queue arrives. The controlled comparisons use the instant the host sees the last token. Transformers reports a batch return and SGLang reports a queue return.

### Measure the last part of the queue

1. In the output from `training.reuse.stream_export`, open `tail.csv`. Each row pairs one queue order and repeat across the fixed and expanding trees. The queue first has spare rows when fewer than two or four requests remain and every prompt has entered the decoder.
2. For rows marked `eligible`, compare the number of calls, verification rows and tokens after that boundary. The comparison requires the same assignment, prior verification decisions and complete output tokens. The ratio of fixed calls to expanded calls gives the break-even ratio of mean times per call.
3. Compare the measured `mean_step_ratio` with `break_even_ratio`. For example, a change from eight calls to seven saves time if the ratio stays below 8/7. The interval runs from the host receiving the last completion at the boundary to the host receiving the final answer. It includes decoding, bookkeeping and any updates still underway at the first timestamp. Use whole-queue time to judge overall savings.
4. Keep every excluded comparison in the table. A tie at the final call leaves no remaining interval. A new prompt at the boundary includes prefill work. A changed prefix or output breaks the match. Timestamps with insufficient resolution leave the interval uncertain. Each of these conditions leaves the paired time ratio empty.

### Combine the vocabulary calculation across DSpine requests

1. For the CPU comparison, use release `a13fbea` and set `answers` to the recorded requests and answers from job 14391272. The input check reads both files. The arithmetic panel supplies the grading questions.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/ranking_probe.sbatch grouped "$answers"
```

2. For the recorded comparison, set `run` to the output of job 14394147. From the current checkout, export all four tables. The exporter verifies the registered inputs, reconstructs the prefix of each request and grades every answer.

```bash
args=(--folder "$run" --root "$root" --study "$panel" --tokenizer "$tokenizer")
for view in totals answers checks projections
do
    python3 -m training.reuse.slot_cpu "${args[@]}" --grouped --view "$view"
done
```

3. In the files with `14394147` in their names, compare `tree4`, `individual` and `shared`. Each method returned 1,856 tokens and the same eight correct answers. The CPU probe also ran both vocabulary calculations on identical inputs during the shared run. Each comparison used 15 positions and 151,936 vocabulary entries. Across 164 drafts, all 373,762,560 scores and all proposed trees matched. The shared method uses one vocabulary call per active group, or 51 calls for the queue. Both methods still make 164 private passes through the draft transformer.
4. For the GPU comparison, use release `62c10a5`. Run the controlled job first. Once the checks and the native SGLang test pass, run each mirrored panel in its own allocation.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --grouped width 8 "$panel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --grouped --mirrored dspine-width 8 "$panel" "$kernel"
sbatch --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --grouped --mirrored dspine-width 30 "$panel" "$kernel"
```

5. With the original inputs mounted, use the `stream_export` command above. Check `projection-checks.csv` for agreement and `capture.csv` for graph setup time and additional allocated memory. In `allocations.csv`, compare `separate` with `individual` to measure replaying one graph per request or one per active group. Compare `individual` with `shared` to measure one vocabulary multiplication per request or one per group. Check complete queue times, token counts and answer grades against the released chain, native DSpine and ordinary generation. The CPU results establish arithmetic agreement on these inputs. GPU timing and numerical checks determine the effect on that hardware.

### Test reuse of Qwen's vocabulary scores

The original Compact predicts from three intermediate Qwen layers. Our history model adds a weighted average of earlier states to each of seven predicted vectors. The score experiment separates two changes to that model. The first change applies the learned channel weights only to the current prediction. The second reads Qwen's final state at each earlier position. Since Qwen has already projected each final state into vocabulary scores, the second change permits reuse of those scores during generation.

1. From the pinned source directory for each stage, verify `release.sha256`. Set `features` to the frozen validation folder from job 14371435. Set `panel` to the arithmetic panel from job 14372867. Use the source revisions below to reproduce the existing run. The paths in `score_benchmark.py` identify the exact CPU runs for this comparison.
2. At revision `c9e911b`, compute the three intermediate states and the final state for the last 32 tokens before each anchor. Job 14393909 records how often the intermediate states match the previous feature extraction exactly.

```bash
sbatch training/reuse/ranking_probe.sbatch score-context "$features"
```

3. At revision `dfe9782`, set `contexts` to the resulting folder containing `contexts.json`. Train the three students together on one CPU allocation. A separate optimizer updates each student. Check the common initialization, 2,048 training replies, 129,260 starts, 897,637 valid labels and 256 updates in the final record. Job 14393943 writes `original.pt`, `separate.pt`, `scores.pt` and `trained.json`.

```bash
sbatch training/reuse/shortlist.sbatch --scores "$features" "$contexts"
```

4. At revision `402bfe8`, set `models` to the training folder. Run the comparison from job 14393959. The program reconstructs every training start and checks all five source checkpoints. It evaluates the score model twice, once with the direct projection and once with the cached scores.

```bash
sbatch training/reuse/ranking_probe.sbatch score-replay "$features" "$contexts" "$models"
```

5. In `paired.csv`, separate the 128 selection windows from the 256 additional conversation groups. Compare `separate` with `original` to isolate channel scaling. Compare `scores` with `separate` to isolate the historical value. Compare `cached` with `scores` to measure changes in proposals from reduced precision. The 15-node and 31-node trees each use the same seven positions as the chain. The two external controls use the original Compact checkpoint and our previous learned history model at the same update.
6. At revision `eafe610`, verify the CPU receipts before measuring full responses on an A6000, L40 or L40S. Job 14393971 uses the following command. For an independent rerun, update the context, training and replay locations in `score_benchmark.py` with the new job identifiers. Stage the change in a new release. Preserve the checkpoint, training and panel checks.

```bash
sbatch training/reuse/native.sbatch scores 8 "$panel"
```

7. For each model, compare its native chain with ordinary Qwen in the same implementation. Use `target/serial` for the accelerated verifier. Compare `compact-cached` with `compact-scores` for the same weights and search rule. Compare `compact-folded` with `compact` to measure the narrower projection on its own. Each timed request includes prompt processing, construction of its private history and all accepted-row updates. The run records one-time matrix construction and storage separately in `controlled/checks.json`. Each paired sample consists of one question with both repeats across every method.

### Count the cost of constructing the vocabulary projection

1. With the original responses, frozen panel and tokenizer available, set `allocation` to the completed scores run. Rebuild the answer grades and timing tables from the latest checkout. The command writes a CSV table to standard output.

```bash
python3 -m training.reuse.score_cost --folder "$allocation" --root "$root" --study "$panel" --tokenizer "$tokenizer"
```

2. For each method, compare the request total in `timed_seconds` with `charged_seconds`. The second column adds one construction of the folded matrix. For score reuse, the measured setup also includes one history allocation. Each row describes deploying a single policy. The setup column covers the extra projection work. The measurement excludes common model loading and CUDA graph capture. The charged cost per correct answer includes every attempt. When a method answers zero questions correctly, the field stays empty.
3. For `compact-cached` and `compact-folded`, read `direct_control` to identify the same checkpoint and search rule. The controlled comparison requires identical output tokens. The estimated payback count assumes that the measured mean time per request persists. Divide the setup time by the mean saving, then take the first integer strictly above that ratio. A tie or slower request leaves the field empty.
4. Report the allocator peak once for the whole process. All 27 policies share the process during timing. Each folded projection adds 311,164,928 bytes. Score reuse also adds 9,724,544 bytes per active history. Keep the score buffer calculations separate from measured memory use. The operand column counts one logical read of the 32-row score matrix per draft. Resetting the buffer and copying prompt scores have separate columns. These counts describe tensor data. Hardware caches affect the actual traffic.
5. In the two update columns, inspect both limits. The decoder skips the final history write. The trace records the total length, the number of rounds and a digest of individual advances. Each round contributes one through eight tokens. The exporter bounds the possible writes using every feasible length of the last advance.

### Test whether a history lookup helps more when the drafter can branch

The four Compact models in each comparison share the training data, step count and evaluation groups. The original model samples up to 64 starts per reply. Dense training raises that limit to 512. The history model reads earlier Qwen states. The adapter uses the same number of added parameters to transform the current slot. The three initializations use seeds 42, 43 and 44. The order of the training conversations stays fixed.

1. For the CPU replay at `7fb0440`, set `features` to job 14371435. Set `history` and `coverage` to the folders from jobs 14393010 and 14393011. Check all 12 weight files against `width_students.py`.
2. From the staged release, submit the following command. Job 14394204 runs this comparison with 16 CPU threads.

```bash
sbatch --output="$study/logs/%x-%j.log" --mem=64G --time=01:10:00 training/reuse/mtp_replay.sbatch \
  --first-choices --features "$features" --history "$history" --coverage "$coverage"
```

3. At revision `c856d71` or later, set `common` to the resulting directory. Use an unused directory for `tables`. The exporter checks the original rows and the file hashes before writing anonymous path lengths, per-model totals and paired differences.

```bash
python3 -m training.reuse.width_report --history "$history" --coverage "$coverage" \
  --common "$common" --out "$tables"
```

4. In `windows.csv`, check `same_prior` across all 3,072 rows. All original match lengths repeated on one machine. The field `first_rank` records the position of Qwen's first token in the list of 16 choices. Zero means that the list omitted that token. Each `firstK` tree reserves exactly K choices for the first token. The remaining nodes extend those choices in descending order of path probability.
5. In `matches.csv`, sum `at_least_1` through `at_least_7` to reconstruct the number of consecutive matches. Within a model and initialization, `gain` counts matches added to the original chain and `loss` counts matches displaced. Their difference gives the net change.
6. In `effects.csv`, compare the history read with dense training. Each of 10,000 resamples draws 256 whole conversations and keeps every model and seed for each selected conversation. A suffix of `_initial` measures coverage of the first token. The measure `tree31-chain` tests whether the extra matches from branching differ between models.

Across the three initializations, the history model matches 568 tokens on a chain and 1,072 with 31 candidates. Dense training matches 573 and 988. With eight first choices each, the two models cover the first token 588 and 535 times in 768 trials. The analysis explores 256 conversation groups. The intervals condition on three initializations. All 108 comparisons use the same observations.

7. At `6b1e7c4`, run the following command for each initialization. Set `panel` to the folder containing `panel.json` from job 14372867. Jobs 14394212 through 14394214 use eight arithmetic questions. Job 14394215 uses 30 mixed prompts at seed 42.

```bash
sbatch --output="$study/logs/%x-%j.log" --mem=56G --time=02:25:00 \
  training/reuse/native.sbatch retrieval-width-42 8 "$panel"
```

8. Within each allocation, compare every checkpoint's native chain with ordinary Qwen using `target/hf`. Compare `graph-7` and the two trees against `target/serial`. Also check `transformers/generate` and the native chain of each checkpoint. The primary width comparison uses the learned history model at 15 candidates and the original at 31. Compare both models at 15 and at 31 to separate architecture from width. Check output identity, numerical grades, GPU time per token and GPU time per correct answer. Mixed prompts use a 128-token limit and lack answer grades.

### Select a vocabulary once from the first DSpine proposal

On the first ten development responses, job 14373604 needed 171 checks for a 31-node tree with the full vocabulary. Restricting DSpine to the 32,768 most frequent training tokens increased the count to 175. The four extra checks might consume the time saved by the smaller projection. We test whether the first proposal helps choose a better list for each request.

The drafter scores all vocabulary entries on the first call. For each token, take its largest log probability over the proposed positions. Reserve 1,024 rows in a fixed-size output matrix. Keep the most frequent training tokens in the other rows. Use the reserved space to hold tokens that score well at any position in the first draft. In the combined version, insert distinct tokens from the last 512 input positions, including the anchor, before filling the remaining space. Break score ties by global token ID. Freeze the list until the end of the request. Every verifier call retains the full Qwen vocabulary.

Use identical total capacities of 8,192 and 32,768. Compare frequency alone, frequency after a full first pass, input tokens with frequency filling the spare rows, scores alone and input tokens followed by scores. The full first pass gives the four full-first methods the same starting point. The first-pass control separates the benefit of scoring all entries once from the benefit of the list itself.

The primary screening comparison uses 23 draft positions, 31 best-first nodes and 32,768 entries. Compare the combined list with the control that uses frequency after a full first pass. Also compare both with unrestricted DSpine. Reproduce the earlier 171 and 175 counts with the original 15-position protocol. Then compute the first draft using Qwen states from the prompt alone. Keep the new and earlier protocols separate. Preserve the ten and twenty development responses as separate panels. Both sets have already informed earlier studies. A fixed-answer replay measures checks. Full GPU timing must include list selection, weight gathering, proposal generation and verification.

1. In the staged directory, set `transfer` to `$study/offline/9ff888c55b8e7cc5ace44ad09d8cd0fd141329c1/14371660-0`. Run the original ten and the next twenty responses separately.

```bash
sbatch --time=04:30:00 --output="$study/logs/%x-%j.log" training/reuse/vocabulary.sbatch --forecast
sbatch --time=06:30:00 --output="$study/logs/%x-%j.log" training/reuse/vocabulary.sbatch --forecast --transfer "$transfer"
```

2. In `counts.csv`, use `historical` and `restricted` for the reproduction. The main test uses `prompt`, depth 23 and `best`. The `projected_rows` column counts vocabulary rows per drafter call, summed over the answer. Multiply by depth for the number of proposed position and vocabulary row pairs. The CPU program takes columns from the full scores, so these counts describe a possible reduced implementation.
3. In `advances.jsonl`, start at position zero and advance by the reported number of positions until the last output token. Check the total against `calls`. The first call for each adaptive rule must have the same advance as unrestricted DSpine. A missing token at a hypothetical start can have no effect if generation skips that start.

4. Set `ten` and `twenty` to the two output directories. From the repository root, verify every step and the earlier reproduction. Run the analysis with a new destination directory.

```bash
python -m training.reuse.forecast_report --ten "$ten" --twenty "$twenty" \
  --original measurements/results/qwen3-draft-reuse/vocabulary-14373604.csv --out "$dest"
```

5. Inspect `replication.csv` for differences in any earlier count. In `effects.csv`, positive values of `saved_fraction` mean fewer checks. The pooled primary row compares the combined method with the full-first frequency method across 30 answers. Each bootstrap draw keeps all examples from the same benchmark together. We draw ten benchmarks with replacement 10,000 times using seed 20261213. We retain the first and second panels separately to show how much each contributes.

### Measure actual output matrices on complete DSpine requests

We keep Qwen's full output matrix and give DSpine its own packed rows. A 32,768-row matrix takes 256 MiB at 4,096 values per row and two bytes per value. The history of an answer uses one frozen matrix. Selecting 1,024 new rows copies 8 MiB once. These sizes describe the tensors. They exclude ranking, temporary arrays and the memory traffic of the other kernels.

1. From revision `833965b`, test the two matrix sizes and five rules with the released weights on CPU. Job 14395259 generated [the original checks](../../measurements/results/qwen3-draft-reuse/dspine-projection-14395259.csv).

```bash
sbatch --time=01:35:00 --output="$study/logs/%x-%j.log" training/reuse/vocabulary.sbatch --physical
```

2. From revision `2d6b077`, set `panel` to job 14372867 and `kernel` to the verified SGLang directory from job 14389085. Start the eight-question controlled comparison. Insomnia assigned job 14395359.

```bash
panel="$study/offline/0472c3c6e997cc06997bc88af0e614d733f66883/14372867-0"
kernel="$study/native-qwen3-8b/build/wheel-14389085"
first=$(sbatch --parsable --time=00:48:00 --output="$study/logs/%x-%j.log" \
  training/reuse/native.sbatch forecast 8 "$panel")
```

3. Require a successful controlled run for the two native comparisons. Jobs 14395360 and 14395362 repeat the interleaved arms between opposite SGLang process orders. The eight questions measure complete, graded GSM8K answers. The mixed panel uses 30 responses capped at 128 tokens.

```bash
sbatch --dependency="afterok:$first" --kill-on-invalid-dep=yes --time=02:15:00 \
  --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-forecast 8 "$panel" "$kernel"
sbatch --dependency="afterok:$first" --kill-on-invalid-dep=yes --time=02:30:00 \
  --output="$study/logs/%x-%j.log" training/reuse/native.sbatch --mirrored dspine-forecast 30 "$panel" "$kernel"
```

4. Inspect `controlled/checks.json`. Under `forecast`, the two prefixes deliberately force advances of 24, one and 13 after the first proposal. Compare the same hidden states and the same token columns. Review any differences in scores or sets of 16 candidates before attributing changes to the selected vocabulary. The setup rows give elapsed time and PyTorch allocation readings for creating each graph and matrix in a warm process. The reading includes previously loaded methods. Use the before and after values when reporting the incremental allocation.
5. Compare the combined 32,768-token method with the frequency method that starts with a full call. Both share the first draft and matrix capacity. Compare both methods with unrestricted DSpine at 23 positions. Each GPU timer includes the prompt, first full pass when required, vocabulary selection, weight gathering, verification and completion. The per-request score count is 23 times the sum of projected vocabulary rows across calls. The timing records also contain a digest of the ordered matrix IDs.
6. Include serial Qwen, ordinary Transformers, the released chain, ordinary SGLang and native DSpine in the results. Keep output agreement and accuracy distinct. Divide the time for all attempted answers by the number correct. Report the token limit and number of cutoffs in the mixed study.

### Measure one Compact deployment at a time

The interleaved comparison estimates speed by rotating all policies within each question. Its GPU memory peak covers all 27 methods together. The separate deployment run measures the active memory of each policy. It uses the same eight arithmetic questions, five source checkpoints, two warmup prompts and Qwen verifier. The source checks require a completed score replay.

1. Set `panel` to the frozen arithmetic directory from job 14372867. From the staged release, submit the deployment run after the score replay completes.

```bash
sbatch --output="$study/logs/%x-%j.log" --dependency=afterok:14393959 \
  training/reuse/native.sbatch --isolated scores 8 "$panel"
```

2. Review `deployments.csv` for each method and pass. The benchmark loads Qwen and prepares the shared verifier once. It keeps the student weights on the CPU until it transfers a single copy for the current method. It measures transfer, runner construction and graph capture separately. Construction includes any new projection and history buffer. Two warmup prompts precede timing. The run includes ordinary generation through Transformers, serial generation, native Compact generation and the corresponding direct policy for each accelerated implementation.
3. Use `base_bytes` to identify the PyTorch allocation just before transfer. The run records the peaks through setup and warmup, resets the peak counter and measures eight complete answers. The request peak includes the model and verifier. Subtract the recorded base for the additional allocation above that common state. Check the difference after release for persistent allocations. The reserved pool, active allocations and logical score operands describe different quantities. Hardware counters would be needed to measure memory traffic.
4. Compare direct and accelerated versions within the same pass. Each version runs first twice across four deployments. The second and fourth passes reverse their preceding method and prompt order. The `charged_s` field includes the three setup times and eight full requests. It excludes shared Qwen initialization, host copying, warmup, grading and teardown. The column `first_faster_request_count` projects the first strict saving at constant mean request time. A blank indicates that the mean request time did not improve. Check the actual saving on eight requests and its variation across deployments.
5. Use `summary.csv` to review the ranges. Each method makes 32 timed attempts on eight distinct questions. The scorer checks the allocation, prompts, stop rules, hashes, every controlled output and each proposal trace across repeats. It records native token differences and grades all answers. The private files retain the answers for independent grading. Treat these repetitions as measurements of timing stability on the same questions.

### Test first-token coverage on further conversation groups

The development comparison in job 14394204 suggested that the learned history read improves coverage of the first eight tokens on the ranked list. On December 13 we fixed the following test before evaluating any new groups. All twelve checkpoints come from update 256. They include the original model, the current-position adapter, denser training and the learned history read, each at seeds 42, 43 and 44.

Our primary measure is the difference in first-token coverage between the learned read and dense training. A success means that Qwen's first greedy continuation token occurs in the first eight of the sixteen shortlisted candidates. Use the original causal recording with the registered cut and the original conditional ranking. Average the three paired differences for each group. Report the mean across all 256 groups, the per-seed results and a two-sided percentile interval from 10,000 resamples of whole groups with seed 20261213. Keep the fitted initializations together on every draw.

We also record consecutive matches in a chain and in flexible trees with 15 and 31 positions. We measure first-token coverage at one, two, four and sixteen choices. These comparisons and a second recording from a prefix followed by single-token Qwen steps measure sensitivity. The two protocols share a cut, anchor and maximum continuation length. We retain every selected group even when Qwen stops early. The study compares rankings and paths. The GPU runs measure actual generation cost.

1. From the pinned release, set `panel` to the frozen arithmetic panel from job 14372867. Before any inference, run the source and membership checks.

```bash
sbatch --output="$study/logs/%x-%j.log" training/reuse/mtp_replay.sbatch --branch-panel --study "$panel"
```

2. Check the summary in `panel.json`. The sampler traces training and validation turns to the generation exports and verifies the earlier 64-prompt sample. It takes the next 256 eligible groups in the same hash order. It excludes the 128 selection windows, the 256 earlier additional windows and the 64 conversation groups. It checks conversation identities and groups within the local data. It checks tokenized prompts against training inputs, earlier panels, warmups, mixed benchmarks and 32 arithmetic prompts. Two groups can originate from a shared export. These checks cover exact matches in our local data.
3. Record the membership digest and the checksum of `panel.json` before running the evaluation. Keep `members.json` private. The sampler fixes the input identities and cut positions without evaluating any of the models.

4. From revision `ab9ff81`, set `lock` to the private output directory of job 14394607. Start both recordings in one job. Job 14394646 uses the following checksum.

```bash
checksum=e22c885836a46dce42d6c25f028e9d7ad3d04b6a729578189d5ecf077a8a6f44
sbatch --output="$study/logs/%x-%j.log" --time=06:30:00 \
  training/reuse/mtp_replay.sbatch --branch-confirm --study "$panel" --lock "$lock" --checksum "$checksum"
```

5. After the job finishes, set `replay` to its output directory. With the analysis code in this branch, regenerate the four tables. The analysis needs only `panel.json`, `study.json` and `matches.csv`.

```bash
python -m training.reuse.branch_summary --panel "$lock" --replay "$replay" --out "$dest"
```

6. Read the single row with `primary=1` in `effects.csv`. Multiply its difference and interval by 100 to express the change in percentage points. In `seeds.csv`, divide the counts in `first8` by 256. The denominator includes short continuations. The chain and tree columns count consecutive matches across all starts. In `references.csv`, check how often the two Qwen protocols agree on their first token and on their complete continuation. The protocol comparison changes the history computation and how Qwen computes the labels.

### Separate changes to the history from changes to Qwen's reference

The two recording procedures can change both the earlier Qwen states supplied to Compact and the reference tokens used for scoring. A direct comparison between procedures combines the two effects. To measure each effect separately, score a fixed prediction under each reference and repeat this comparison with the other history.

1. Set `lock`, `replay` and `panel` to the output directories of jobs 14394607, 14394646 and 14372867. From revision `a668765`, submit the score comparison. Job 14395159 ran it on ins021.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=01:15:00 --constraint=mem512 --mem=76G \
  training/reuse/mtp_replay.sbatch --cross-references --study "$panel" --lock "$lock" --replay "$replay"
```

2. For each of the nine different continuations, verify the two original score rows for each checkpoint before swapping the reference tokens. The job checks all columns in both rows. Where both references are identical, the score for a given history is already known for both references.
3. Set `cross` to the new job directory. With the analysis code at `6ddba23`, regenerate all four combinations. The comparison uses the same groups, starts and 12 fitted checkpoints throughout.

```bash
python3 -m training.reuse.cross_reference_report \
  --lock "$lock" --replay "$replay" --cross "$cross" --out "$dest"
```

4. In `levels.csv`, use the row with `history=recorded_causal`, `reference=recorded_causal` and `metric=first8` to reproduce the original gain. For each row, divide the counts by 768. The paired estimates use the same 10,000 resamples of conversation groups. In `changes.csv`, each main effect changes one factor from the original computation to the streamed one. The `held_at` field identifies the setting of the other factor. The interaction measures how much the reference effect changes across histories.

### Check how rebuilding the prefix changes Qwen and Compact

1. Set `features` to job 14371435 and `contexts` to job 14393909. From revision `6252aa2`, compare both versions of the confirmed Qwen states. Job 14394020 uses 16 threads on ins043.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=02:50:00 \
  training/reuse/ranking_probe.sbatch prefix-drift "$features" "$contexts"
```

2. In `comparisons.csv`, group rows by `pair` and layer. The field `squared` sums squared differences. The field `energy` sums the squares of the first input. Divide the two sums and take the square root for the relative error. This calculation gives 1.002% across all 384 windows and three layers in the `saved` comparison. Retain the separate maximum errors.
3. In every eighth window starting with the first, check the seven additional comparisons. At fixed length, replacing each token from the anchor onward changed zero of 144 arrays. Comparing the long and short inputs changed 137 with the cache enabled and 137 with the cache disabled. Changing cache use alone at the shorter length changed three. These results describe 48 cases on this host.
4. In `predictions.csv`, keep the original greedy labels fixed. Compare tree path membership, match lengths and the number of changed first choices. Rebuilding the prefix changed one 31-node match length for each model on the additional set. The total rose by one for both models.
5. To check the labels themselves, run `fresh-reference` with the original features at revision `9f4314d`. This step generates a new greedy continuation from scratch at each prefix. Keep the original and regenerated token IDs in the private experiment directory. The public `agreement.csv` reports the first difference and the score margin at the last shared prefix.
6. After both training and regeneration finish, use `dual-reference` at `90228cb` to grade one set of proposals with each reference. Set `references` to the results directory from step 5 and `models` to the directory from job 14393943.

```bash
sbatch --output="$study/logs/%x-%j.log" --time=11:40:00 \
  training/reuse/ranking_probe.sbatch fresh-reference "$features"
sbatch --output="$study/logs/%x-%j.log" --time=01:45:00 \
  training/reuse/ranking_probe.sbatch dual-reference "$features" "$contexts" "$models" "$references"
```

## Evaluate frozen methods on independent prompts

The confirmation study asks whether the selected drafters reduce the time Qwen3-8B needs to answer new requests. First compare elapsed time on identical outputs. Then measure GPU time per correct answer within each scored task. Freeze each method, checkpoint, engine, software revision and set of search parameters before generating the first test response.

### Select the prompts

1. In the private training root, place the six prepared comparison and reserve files from `heldout.SOURCES` under `benchmarks/inputs`. Keep the answer keys on the scoring host. Stage the clean source release as described under [Run and verify](#run-and-verify).
2. From the release directory, submit the CPU overlap search. Use a new private output directory for each run.

```bash
umask 077
pool="$study/public/57c672c53998a5db520059dd62f34984c2b369a1/14371690-0"
out="$study/heldout/$REUSE_COMMIT"
mkdir -p "$study/heldout"
sbatch --output="$study/logs/%x-%j.log" training/reuse/heldout.sbatch "$pool" "$out"
```

3. After the job finishes, check the SHA-256 digest of `panel.json` against `heldout_keys.RECEIPT`. Pass the receipt to `heldout.verified` to rebuild the order and token IDs. Keep the receipt private because the tokens encode the prompts.

The screen removes shared instructions and checks the remaining text against prior development prompts. It also checks both prompts and answers for 18,618 training records, 2,098 validation records and 55,936 supplemental records. A full normalized match or twelve consecutive words in common triggers exclusion. Public model pretraining may have included these tasks.

The screen excluded 70 of 1,536 candidates, including 62 code tasks, six math questions and two conversation prompts. The fixed ordering uses the SHA-256 digest of the protocol and prompt ID within each group. The selection draws from the comparison pool first. One reserve writing prompt fills the final conversation quota.

| Task | Selection | Scored outcome |
| --- | --- | --- |
| GSM8K test | 24 per question length band, 96 total | Exact numerical match in the final box |
| HumanEval | 12 per prompt length band, 48 total | First raw completion passes the released tests |
| MT-Bench | Six per category, 48 first turns | Blinded preference with ties and unjudged cases recorded separately |

### Measure time and answer quality

1. Pair every method with ordinary Qwen in its own engine on the same physical GPU. Use BF16, greedy generation, the frozen chat template with thinking disabled and a limit of 2,048 new tokens. Record each GPU model and software version. Keep the H100 and exploratory GPU results separate.
2. Run two warmed repeats in opposite method order. At concurrency one, serve one prompt at a time. At concurrency four, submit each consecutive group of four together. The next group starts after all four requests finish. Keep group membership fixed across methods and repeats.
3. Time each request from submission through its final token. For concurrent work, count elapsed GPU time once per group. Record the first emitted token time when the engine exposes that event. Report completion rates, token agreement, throughput, median and 95th percentile latency, peak GPU memory and GPU seconds per 1,000 generated tokens.
4. Score the first completion for each prompt in each repeat. Count capped and failed answers in total elapsed time. Divide total elapsed GPU seconds by the number of correct answers. When a method earns zero correct answers, report that count and leave its cost per correct answer undefined. Keep the two repeats together in 10,000 paired resamples of prompts or concurrent groups. Report results separately for each task.
5. Check the generated token IDs against the corresponding ordinary Qwen runs and across repeats. Reserve a claim of exact speedup for complete agreement and a positive lower confidence bound on paired time savings. For differing responses, report measured time and quality together. The conversation comparison covers the selected first turns and requires separate judgments.

### Qualify the code interpreter

1. On the scoring host, use the project Python environment with `wasmtime==51.0.0`. Set `HPML_WASI_ZIP` to the [CPython 3.15.2 WASI archive](https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip). The worker verifies the archive against `code_sandbox.DIGEST` before extracting the guest standard library.
2. From the repository root, run the checks with the archive available.

```bash
export HPML_WASI_ZIP="${HPML_WASI_ZIP:?Set the path to the verified CPython WASI archive}"
PYTHONPATH=.:tests python3 -B -m unittest test_heldout test_math_panel test_heldout_keys test_code_sandbox
```

3. Before grading the first model response, check all 48 official HumanEval solutions in the same guest. Use the [original compressed archive](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) on the scoring host. Set `benchmarks` to the local benchmark library and `receipt` to the private `panel.json` file. Set `human` to the compressed archive.

```bash
python3 -B -m training.reuse.qualify_keys --benchmarks "$benchmarks" --receipt "$receipt" \
    --source "$human" --wasm "$HPML_WASI_ZIP"
```

The check matched all 48 prompts, entry points and test suites to their official records. All 48 reference solutions passed. The same tests rejected 48 deliberately failing assertions and 48 runtime errors. The math grader accepted all 96 reference numbers in the required format. These controls verify the grading procedure. Score model responses separately.

4. After timing, use `heldout_keys.selected` and `read_keys` to verify the prompts and references. Pass each decoded response and its stop flag to `mark`. For code, supply the runner from `code_sandbox.isolated`. The scorer appends the exact text to the original Python prompt and calls the released check in a fresh WebAssembly instance. It preserves indentation, Markdown fences and extra prose.

The guest can read its standard library. Each response has a 256 MiB memory limit, 12 billion Wasmtime fuel units, a 12-second process deadline and a 256 KiB output limit. Record syntax failures, assertion failures, runtime errors and resource limits separately. A guest runtime can differ from a conventional Python installation. Inspect environmental failures before interpreting pass rates.

### Qualify simultaneous requests on development questions

Before timing the independent panel, compare the same four development questions at concurrency one and four. Use the first question in each prompt length quartile. Ordinary Qwen serves as the reference. DSpine proposes chains at 15 and 31 positions and a 31-node tree with depth up to 31. In the same implementation, released xPress uses a shortlist of 512 tokens per position. The local Compact checkpoint at 4,608 updates proposes up to seven consecutive tokens in a chain or a 31-node tree.

1. Prepare a clean checkout of the measured commit in `$private/source/$REUSE_COMMIT` with the release manifest. Set `root` to the training directory, `panel` to the screened GSM8K development directory and `match` to the matched Compact training run. Keep the development and independent inputs separate.
2. Compile the verifier kernels on a CPU worker. The compiler checks the product and attention shapes for Ampere, Ada and Hopper. The GPU program checks the actual arithmetic on the assigned device.

```bash
cd "$private/source/$REUSE_COMMIT"
mkdir -p "$private/logs" "$private/groups"
export HPML_TRAIN_ROOT="$root"
sbatch --parsable --output="$private/logs/%x-%j.log" training/reuse/compile_groups.sbatch
```

3. After the CPU tests pass, launch both hardware comparisons from the same checkout.

```bash
run=training/reuse/packet_study.sbatch
sbatch --parsable --job-name=hpml-group-dev --constraint='A6000|l40|l40s' --gres=gpu:1 \
  --output="$private/logs/%x-%j.log" "$run" "$panel" "$match" "$private/groups"
sbatch --parsable --job-name=hpml-group-h100 --constraint=h100 --gres=gpu:h100:1 \
  --output="$private/logs/%x-%j.log" "$run" "$panel" "$match" "$private/groups"
```

4. In the job directory under `$private/groups/$REUSE_COMMIT`, verify the hashes of `timing.jsonl` and `checks.json` against `complete.json`. Check the digest of `paths.jsonl` against `checks.json`. An interrupted run supplies diagnostic information only.

Each request owns its own attention cache. The implementation joins live requests for the matrix products in Qwen and removes completed requests after each round. The verifier checks 65, 96 and 128 rows against 16-row chunks for five projections. Across five layouts it also checks all 140 combinations of active group and participating request against separate graph executions. Each comparison includes the Qwen hidden states, logits, greedy choices and newly written cache rows.

Each group shares one arrival time. Prompt processing proceeds in order, so later requests include the wait for earlier prompts. The clock records the first and final token returned to the host for each request. The cost calculation counts a group's elapsed time once. Two repeats reverse the entire measurement order. An independent replay checks the path and committed length of every round. Every method must reproduce the serial token IDs for every request. The four questions form one concurrent group, so the exercise checks correctness and timing procedures. The independent evaluation supplies the sample for uncertainty estimates.

### Compare the seven methods with native SGLang and vLLM

The second development comparison adds ordinary Qwen and DSpine in SGLang, and ordinary Qwen and DSpark in vLLM. The same GPU processes six groups of four questions at concurrency one and four. The 24 questions use the established GSM8K development indices 8 through 31. Keep the 192 independent requests sealed during method development.

1. Use the same directory variables as the four-question comparison. Set `kernel` to the directory containing the qualified SGLang wheel and its SHA-256 manifest. The submission script selects a unique output directory for each job.
2. From the verified checkout, submit each comparison separately. The script runs the test suite while copying the pinned Qwen files to private storage on the assigned node. Each file must match its digest before any engine starts.

```bash
export HPML_MATCH="$match" HPML_VERIFIED_ROOT="$private" HPML_TRAIN_ROOT="$root"
run=training/reuse/native.sbatch
sbatch --parsable --job-name=hpml-group24-dev --partition=short --qos=free \
  --constraint='A6000|l40|l40s' --gres=gpu:1 --time=05:30:00 \
  --output="$private/logs/%x-%j.log" "$run" --packets --mirrored joint 24 "$panel" "$kernel"
sbatch --parsable --job-name=hpml-group24-h --partition=short --qos=free \
  --constraint=h100 --gres=gpu:h100:1 --time=04:30:00 \
  --output="$private/logs/%x-%j.log" "$run" --packets --mirrored joint 24 "$panel" "$kernel"
```

3. In the allocation directory under `$private/runs/$REUSE_COMMIT`, check `complete.json`, `totals.csv` and `comparisons.csv`. To verify the results later, set `result` to that directory. Use the original checkout and GPU label. The verification command checks the persistent Qwen files and reconstructs both tables without writing to the run directory.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.packet_joint verify \
  --root "$root" --study "$panel" --match "$match" --gpu "$gpu" --out "$result"
```

Every native engine starts twice. The second pass reverses the order around the shared verifier. Each elapsed time covers the request group from submission through the final output. Each GPU second counts once per group. A separate field records whether both methods agree on every token in both orders. The comparison also checks agreement with each engine’s own target. For task cost, divide total elapsed time by the number of correct completions. Include the time spent on errors and truncated responses.

The confidence intervals resample full groups at concurrency four and individual prompts within length quartiles at concurrency one. Both repeats stay together in each draw. The experiment has six independent group units at concurrency four. We report internal engine latency separately from host return times. A blank field indicates that the engine supplied no comparable reading.

### Batch the 31-position DSpine draft across active requests

The original Golem implementation batches Qwen verification and runs a separate DSpine draft for each request. The `dspine/batched-31` experiment also batches DSpine's input projection, attention projections, feed-forward layers and vocabulary projection. Four active requests contribute 128 draft rows and 124 vocabulary rows because each draft has one anchor. Each request keeps its own attention cache, predecessor messages and 31-node tree. When only one request remains, the graph runs the original draft.

1. Stage the measured commit under `$private/source/$REUSE_COMMIT` with its `release.sha256` manifest. Use the training root, screened panel and pinned SGLang wheel from the preceding comparison. The launcher copies verified Qwen files into the job's local scratch directory.
2. To check the controlled paths on the first four development questions, run the pilot on an A6000, L40 or L40S.

```bash
cd "$private/source/$REUSE_COMMIT"
export HPML_TRAIN_ROOT="$root" HPML_VERIFIED_ROOT="$private"
mkdir -p "$private/logs"
run=training/reuse/native.sbatch
sbatch --parsable --job-name=hpml-golem-pilot --partition=short --qos=free \
  --constraint='A6000|l40|l40s' --gres=gpu:1 --cpus-per-task=13 --mem=80G \
  --output="$private/logs/%x-%j.log" "$run" --golem-only --mirrored dspine-depth 4 "$panel"
```

3. For the paired comparison, submit the 24 development questions at indices 8 through 31. The program runs SGLang Qwen and native DSpine on each side of the controlled comparison and reverses the order on the second pass. Each method serves every question alone and in a fixed quartet.

```bash
sbatch --parsable --job-name=hpml-golem-dev --partition=short --qos=free \
  --constraint='A6000|l40|l40s' --gres=gpu:1 --cpus-per-task=13 --mem=80G \
  --output="$private/logs/%x-%j.log" "$run" --golem --mirrored dspine-depth 24 "$panel" "$kernel"
```

4. In `$private/runs/$REUSE_COMMIT`, set `result` to the completed job directory and `gpu` to the GPU label. The launcher checks the receipts at completion. To check them again from persistent storage, run the read-only verification command.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.golem_joint verify \
  --root "$root" --study "$panel" --gpu "$gpu" --out "$result"
```

5. In `totals.csv`, compare `tokens_s` and `gpu_s_correct` separately at each concurrency. Each group contributes its elapsed time once, including prompt processing and incorrect answers. Check `equal_target` and `equal_controlled` before interpreting a native comparison. In `comparisons.csv`, positive `saved_pct` means lower elapsed time. The intervals keep both passes together and resample six quartets at concurrency four. The pilot has one quartet and supplies no interval.
6. In `controlled/checks.json`, inspect `stats.changes` for differences in proposed trees and accepted advances. A change in the number of rows in a BF16 matrix product can alter a draft choice. Every controlled run must reproduce the serial Qwen tokens exactly. Every single-request Golem run also has to reproduce the original proposal path. GPU checks cover all 15 active subsets and test cache writes before timing.
7. In `components`, group the separate replay measurements by `live` and `clock`. The replay separates prompt processing, drafting, Qwen verification, host readback and cache updates. The CUDA stream clock includes gaps between launches. The host wall clock includes waiting for GPU work, while the thread clock measures CPU time on the calling thread. The clocks overlap, so use each clock independently. The throughput comparison uses the two uninstrumented passes.

### Test a fixed draft vocabulary in Golem

**Both DSpine arms build a 31-node tree from 31 draft positions.** The control scores all 151,936 rows with the original Tencent selector. The candidate scores the 32,768 most frequent training IDs and breaks ties at rank 16 by the lowest global token ID. Qwen3-8B verifies each tree with its full output matrix. Every final token must match serial greedy Qwen.

The frequency list counts 14,498,356 completion tokens from 18,432 training replies selected with seed 42. The loader checks the hashes of both data splits and the resulting order of 67,214 IDs. Validation replies contribute no counts. The four owners share one 256 MiB BF16 matrix and keep private draft caches.

1. From the staged release, submit the first four screened GSM8K development questions. The launcher accepts an A6000, L40 or L40S.

```bash
cd "$private/source/$REUSE_COMMIT"
export HPML_TRAIN_ROOT="$root" HPML_VERIFIED_ROOT="$private"
run=training/reuse/golem_readout.sbatch
log="$private/logs/%x-%j.log"
sbatch --parsable --output="$log" "$run" 4 "$panel"
```

2. After the pilot prints `VERIFIED`, set `pilot` to its output directory under `$private/runs/$REUSE_COMMIT`. Submit the six quartets at indices 8 through 31. The launcher verifies the pilot from the same release and records its receipt hash.

```bash
sbatch --parsable --output="$log" "$run" 24 "$panel" "$pilot"
```

3. For the development run, set `result` to its output directory and `gpu` to its device label. Rebuild the measurements from the saved token paths and clocks. To verify the pilot alone, use its directory and GPU label with `--count 4` and omit `--pilot`.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.golem_readout verify \
  --root "$root" --study "$panel" --gpu "$gpu" --out "$result" --count 24 --pilot "$pilot"
```

4. In `checks.json`, read `results.comparisons` for the full-to-fixed elapsed ratio at one request and four requests. A value above one favors the fixed head. The two timed passes reverse the entire schedule and include prompt processing through the last visible token. The 24-question intervals resample prompts within length quartiles or whole quartets, keeping both passes together.
5. Compare `results.totals` for tokens per second, GPU seconds per correct answer and elapsed seconds with one packing operation per load. The `setup` section reports frequency counting and packing separately. The `replay.mean_us` section reports warmed CUDA microseconds per 31-position call on four matched hidden states. The combined measurement covers projection, selection and ID mapping. The separate `results.components` replay records how much time each stage uses as requests finish.

### Test Qwen weight reuse across Golem verification tiles

**The experiment changes how Qwen assigns row tiles to GPU work units.** Each active request submits an anchor and 31 DSpine candidates. Three or four requests produce 96 or 128 rows, so Qwen projects the rows in two 64-row tiles. The baseline places the row tile on grid axis 2. The candidate pairs adjacent IDs on axis 0 so both programs read the same weight columns and the same slice of the reduction dimension. If the GPU reuses those weights in its L2 cache, verification may run faster. Both grids keep the same arithmetic, attention, original per-request Golem draft and cache layout.

1. In the checked release for the preceding comparison, set `root`, `private` and `panel` to the training root, private workspace and screened GSM8K development panel. To check the projection kernels on a CPU worker, submit the existing compiler job.

```bash
cd "$private/source/$REUSE_COMMIT"
export HPML_TRAIN_ROOT="$root" HPML_VERIFIED_ROOT="$private"
mkdir -p "$private/logs"
log="$private/logs/%x-%j.log"
sbatch --parsable --output="$log" training/reuse/compile_groups.sbatch
```

2. To check the first four development questions, submit the pilot. The launcher selects one A6000, L40 or L40S and stages the verified Qwen weights in local scratch.

```bash
run=training/reuse/golem_tiles.sbatch
sbatch --parsable --output="$log" "$run" 4 "$panel"
```

3. When the pilot prints `VERIFIED`, submit the six development quartets at indices 8 through 31.

```bash
sbatch --parsable --output="$log" "$run" 24 "$panel"
```

4. Under `$private/runs/$REUSE_COMMIT`, set `result` to the completed job directory and `gpu` to its device label. To check the pilot, set `count=4`. To check the six quartets, set `count=24`. From the same release, reconstruct the results with the persistent model files.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.golem_tiles verify \
  --root "$root" --study "$panel" --count "$count" --gpu "$gpu" --out "$result"
```

5. In `checks.json`, compare `results.totals` for tokens per second and GPU seconds per correct answer. The host clock covers each quartet from prefill through the final response, including errors and capped responses. The two passes reverse the grid order for each quartet. Each timed response must match serial Qwen exactly. After timing, a separate replay checks that both grids produce the same trees and decisions and reproduce every timed advance. The field `calls_by_live` counts verifier calls as requests finish.

6. Read `results.end_to_end.speedup` as baseline time divided by candidate time. A value above one favors the candidate. The 95% interval resamples complete quartets 10,000 times and keeps the two passes together. The pilot supplies a point estimate. The six-quartet interval describes this development sample.

7. In `results.verifier`, inspect the CUDA time at each active request count. Each probe uses the first proposal trees from a development quartet and rotates the selected requests across quartets. Before timing, the program checks every hidden state, logit, greedy token and new cache entry. A separate qualification covers all 15 active subsets and tests five projection shapes at 65, 96 and 128 rows. The probe runs eight paired trials. Within each trial, the program warms each graph once and times four replays per grid. The one- and two-request controls share the same graph. The probes measure graph execution on prepared inputs. Use the complete response timings to judge throughput.

### Test grouped attention across private Golem requests

**The grouped verifier launches three attention kernels per Qwen layer for two to four active requests.** The baseline launches three kernels per request. Both schedules share the same single-request graph. Each request keeps its own key and value cache, 32-row tree and absolute 64-position attention tiles. Both runs use the original projection grid and one DSpine draft per request.

1. From the same verified release, compile both attention schedules on an allocated CPU worker. The compiler targets SM86, SM89 and SM90.

```bash
python="$root/envs/baselines-torch291-cu126/bin/python"
"$python" -B -m training.reuse.compile_private
```

2. With the same panel and log settings, submit the four-question pilot.

```bash
run=training/reuse/golem_tiles.sbatch
sbatch --parsable --output="$log" "$run" --private-attention 4 "$panel"
```

3. After the pilot prints `VERIFIED`, set `pilot` to its output directory under `$private/runs/$REUSE_COMMIT`. Submit the six development quartets. The launcher verifies the pilot again and records its receipt hash.

```bash
sbatch --parsable --output="$log" "$run" --private-attention 24 "$panel" "$pilot"
```

4. From the same release, set `result` and `gpu` to the development run directory and GPU label. Reconstruct the comparison with the persistent weights.

```bash
"$python" -B -m training.reuse.golem_private verify --root "$root" --study "$panel" \
  --count 24 --gpu "$gpu" --out "$result" --pilot "$pilot"
```

5. In `checks.json`, compare `results.end_to_end` and `results.totals` across the two passes. The uninstrumented wall clock covers prefill through the last token. Separate replays record `results.components` by active request count. The CUDA stream and host clocks overlap.

Both runs check every nonempty subset of the four owners and three reordered groups on two synthetic trees per owner. The first real trees also undergo byte checks at each live count. Each timed answer must reproduce serial Qwen. Separate audits reconstruct the trees and accepted advances for every prompt.

The pilot adds a final replay that compares all hidden states, logits, proposed cache rows and committed prefixes after every step. The replay also checks that idle banks stay unchanged. `lockstep.json` records the owner order and committed lengths for each round. The pilot records the peak allocated bytes for this replay separately in `complete.json`.

### Test wider Qwen projection tiles in Golem

**The `--wide` benchmark compares two 64-row tiles (`baseline`) with one 128-row tile (`wide`) when three or four requests are active.** Each request contributes 32 rows. Both methods share the same CUDA graph for one or two requests and capture separate graphs for three or four. The wider tile applies to projections with at least 4,096 output columns. Key and value projections keep the baseline tiles. Both methods preserve the reduction order along the input dimension `K` and run attention separately for each request with its own cache.

1. From the verified release, use the same environment and log settings as the tile experiment. Compile the kernels for SM86, SM89 and SM90 on a CPU worker.

```bash
sbatch --parsable --output="$log" training/reuse/compile_groups.sbatch --wide
```

2. After compilation succeeds, submit the four-question pilot.

```bash
run=training/reuse/golem_tiles.sbatch
sbatch --parsable --output="$log" "$run" --wide 4 "$panel"
```

3. When the pilot prints `VERIFIED`, set `pilot` to its `wide-4-*` directory under `$private/runs/$REUSE_COMMIT`. Submit the six development quartets. The launcher rechecks the wide pilot against the same release and panel.

```bash
sbatch --parsable --output="$log" "$run" --wide 24 "$panel" "$pilot"
```

4. Set `result` to the completed `wide-24-*` directory and `gpu` to its GPU label. Verify both runs with the persistent model files.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.golem_private verify \
  --wide --root "$root" --study "$panel" --count 24 --gpu "$gpu" --out "$result" --pilot "$pilot"
```

Both runs check five projection shapes at 65, 96 and 128 rows, all 15 nonempty request subsets and three reordered groups. The pilot also compares hidden states, logits and cache contents after every step. Each timed answer must match serial Qwen, and both methods must reproduce the same draft trees and advances.

In `checks.json`, `results.end_to_end.speedup` divides baseline time by wide time. Values above one favor `wide`. Compare tokens per second and GPU seconds per correct answer in `results.totals`. Use `calls_by_live` in each total to see how often the wider tile applies. The one- and two-request timings in `results.verifier` measure variation on the shared graphs.

### Choose the DSpine tree width for each number of active requests

A wider proposal can save a Qwen call when the correct continuation appears on an extra branch. The wider call also costs more work. The experiment tests whether matching the width to the number of active requests reduces GPU seconds per correct answer on one physical card.

1. Use the verified checkout and the directory variables from the previous comparison. Submit both CPU checks. The compiler checks projection, attention and tree search kernels for the A6000, L40 family and H100. The second job checks the frozen development questions and model files.

```bash
export HPML_VERIFIED_ROOT="$private" HPML_TRAIN_ROOT="$root"
run=training/reuse/queue_width.sbatch
log="$private/logs/%x-%j.log"
sbatch --parsable --time=00:50:00 --output="$log" training/reuse/compile_groups.sbatch --switching
sbatch --parsable --output="$log" --cpus-per-task=4 --mem=20G "$run" prepare "$panel"
```

2. After both checks succeed, submit the two GPU runs. Each run selects its own widths. The job records the device and model identities in its output directory under `$private/runs/$REUSE_COMMIT`.

```bash
sbatch --parsable --job-name=hpml-width-dev --constraint='A6000|l40|l40s' --gres=gpu:1 \
    --output="$log" "$run" measure "$panel"
sbatch --parsable --job-name=hpml-width-h --constraint=h100 --gres=gpu:h100:1 \
    --output="$log" "$run" measure "$panel"
```

3. For a completed run, set `gpu` to the recorded device label and `result` to the run directory. In the original checkout, run the following CPU check. The code verifies the persistent model files and rebuilds the selection, answers and cost estimates.

```bash
sbatch --parsable --output="$log" --cpus-per-task=4 --mem=20G "$run" verify "$panel" "$gpu" "$result"
```

#### How the device selects a width

DSpine scores 31 positions for every tree. The width counts the current token and all candidate nodes. With one or two requests, each request can use 8, 16, 32, 48 or 64 rows. With three or four, the available widths are 8, 16 and 32. Qwen handles at most 128 rows in a verification round. Each request keeps its own attention cache and draft history when the width changes.

The first eight development prompts provide the calibration data. At each load, every width sees each prompt equally often. Each probe ends after six rounds or the first completed response. The program checks each prefix against serial Qwen. It divides the sum of decode times by the number of tokens emitted after the first token. The minimum determines the width for each load, with ties going to the smaller width. The program writes `selection.json` before evaluating prompts 8 through 31.

#### What the comparison measures

All 24 evaluation requests run in two settings. In the first, six groups of four finish separately. In the second, all 24 arrive together and each free slot admits the next request immediately. The second pass reverses group and method order. The prompt order within each group stays fixed. The controls include serial Qwen, the 31-position chain and three fixed tree widths. The `last48` and `last64` controls change from 32 rows to 48 or 64 when one request remains. The `total128` control gives 64 rows to each of the final two requests and keeps that width for the final request.

The acceptance check reconstructs each path from the candidate tokens, parent links and target predictions. Each timed response must match the full audit and the tokens from running Qwen individually. The wall clock covers all prompt processing, scheduling and generation through the final synchronization. The per-round host intervals include work carried over from prior calls. Use the full elapsed time for cost estimates.

The cost calculation charges every attempt and counts each group clock once. Each request shares an arrival time with the other members of its group. The program reports time to admission, first token and completion. It also estimates the number of requests needed to recover the calibration time at the observed traffic mix. Calibration includes the serial checks, probes and selection. Shared graph setup and the separate correctness audit appear outside the service clock.

The paired interval enumerates all 46,656 ways to draw six groups with replacement. Each draw keeps both timing passes together and selects the fastest fixed tree again. The single queue of 24 supplies a descriptive result. Both settings use previously studied development data.

#### Compare response times for 24 simultaneous arrivals

The original grouped measurements start a fresh clock for each group of four. The refill measurement starts one clock for all 24 requests. Each original latency describes its own arrival pattern.

To compare the two scheduling rules on a common arrival clock, use the checkout containing `queue_arrivals.py`. Set the same variables as in the verification step and run the CPU analysis.

```bash
sbatch --parsable --output="$log" --cpus-per-task=4 --mem=20G "$run" arrivals "$panel" "$gpu" "$result"
```

The program verifies the original measurements before reconstructing the grouped schedule. It restores the queue's input order in both timing passes. Each group waits for the previous groups to finish. For example, if the first group takes three seconds, the fifth request waits at least three seconds for admission. The reconstruction adds those three seconds to its admission, first token and completion times. It assumes that the next group starts immediately after the preceding group synchronizes. Changes in device state between groups can affect a continuous run.

The `ARRIVALS` record gives the original group latencies, the reconstructed group latencies and the measured refill latencies. The analysis pairs responses by request within each timing pass. It reports the mean change and counts how many responses finish earlier, later or at the same time. GPU seconds count the same six measured intervals once each. The reconstructed wait changes the latency estimate while preserving GPU time. Treat the two passes and their 95th percentiles as descriptions of this single development queue.

## Prepare one Qwen3-8B dataset for all three drafters

The shared dataset lets Compact, DSpark and DSpine learn from the same replies. Each training example contains one complete answer and the full prompt that led to it. For a follow-up, the prompt includes the earlier public Qwen answers. The loss mask selects only the current answer.

### Sources and counting rules

The [DeepSpec split](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/download_and_split.py) reserves 5% of Open-PerfectBlend with seed 42. The [generator](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/generate_train_data.py) requests a new answer at each user turn. The split defines our reference count before we apply the project's exclusions.

The [public Qwen3-8B archive](https://huggingface.co/datasets/heiheiha798/perfectblend-regen-qwen3-8b-non-thinking/tree/4aee8aeb67cf5a0e0b9088bd9b66f2636b0371da) supplies the answers. The publisher reports thinking disabled, temperature 0.6 and top-p 0.95. The exact teacher revision remains unknown. The project pins the tokenizer separately. The archive lists its license as `other`. Keep the source text, token arrays and manifests in the private cluster directory.

The training split retains the project's approved groups within the reference split. The selection code protects the original validation and test families and the frozen local validation prompts. The screen checks prompts and replies against 36 benchmark files and two development panels. A match excludes every eligible reply from the same family. The final pass keeps one example per distinct tokenized prompt across all eight files. Each example allows up to 3,072 tokens for the prompt and answer combined and requires at least two answer tokens.

### Build and read the dataset on Insomnia

1. From the repository root, choose a fresh private directory. The jobs use the existing grouped corpus, local generation exports, benchmark cache, arithmetic panel and pinned tokenizer under the HPML training root.

```bash
umask 077
export HPML_SHARED=$(mktemp -d "$HOME/hpml-shared.XXXXXXXX")
script=training/reuse/shared.sbatch
log="$HPML_SHARED/%x-%j.log"
```

2. Submit the CPU jobs in dependency order. The first two jobs verify the source files and match every user turn. The last two jobs count exclusions and prepare the training examples independently.

```bash
source_id=$(sbatch --parsable --output="$log" "$script" source)
ref_id=$(sbatch --parsable --output="$log" --dependency=afterok:"$source_id" "$script" reference)
sbatch --output="$log" --dependency=afterok:"$ref_id" "$script" counts
sbatch --output="$log" --dependency=afterok:"$ref_id" "$script" prepare
```

3. After both jobs finish, check `reference/reply-counts.json` for the source exclusions. Compare `available.train` with `selection.before_reply_checks` in `train/manifest.json`. The latter count excludes any local validation groups that still appear in the grouped training file. The builder verifies the training shards before publishing the `train` directory.

4. Use the same manifest and row order for every drafter. The reader verifies each file checksum and reconstructs the assistant mask. The trainer can shuffle the rows using one shared seed and compute Qwen features from the stored token IDs.

```python
import json
import os
from pathlib import Path
from training.reuse.shared_rows import iter_replies

folder = Path(os.environ["HPML_SHARED"]) / "train"
manifest = json.loads((folder / "manifest.json").read_text())
rows = iter_replies(folder, manifest)
first = next(rows)
print(manifest["train_replies"], sum(first["assistant_loss_mask"]))
```

## Train six drafters on paired L40S GPUs

Each job keeps the frozen Qwen3-8B model on GPU 0 and trains a drafter on GPU 1. The jobs use the same source conversations. Each method keeps the prefix that fits its context limit. The limit covers the prompt, assistant text, earlier turns and chat markers together.

### Training data

The new preparation starts with the 1,790,316 reply requests in the reference split above. The sampled archive supplies 1,789,112 replies. A [greedy Qwen3-8B archive](https://huggingface.co/datasets/wingchiuloong/OpenPerfectBlend-Qwen3-8B-Regen/tree/6374900dd1eaa1d3cf36ac353e1cff8e87d712df) covers the remaining 1,204. The CPU job checks each missing conversation against its original user messages. Both sources stay private on the cluster.

The selection pass restores repeated prompts in eligible training families and protects the evaluation splits. The screen checks all messages against the benchmark and development panels. A match excludes the entire family across shards. The [DeepSpec parser](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/parser.py) marks the assistant spans in each conversation. Each retained prefix needs at least 14 supervised tokens and one adjacent supervised pair. The index counts each surviving answer span once, including a partial answer at the cutoff. The optimizer processes one conversation at a time, which can contain several replies.

### Training settings

| Method | Maximum tokens | Epochs | Conversations per update | Peak learning rate |
|---|---:|---:|---:|---:|
| Compact | 3,072 | 6 | 112 | 0.0006 |
| [DSpine](https://arxiv.org/html/2609.36173v1#A1) | 3,072 | 6 | 112 | 0.0006 |
| [DSpark](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_8b.py) | 4,096 | 10 | 512 | 0.0006 |
| [EAGLE-3](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/eagle3/eagle3_qwen3_8b.py) | 4,096 | 10 | 512 | 0.0006 |
| [EAGLE-4](https://github.com/NVIDIA-NeMo/Automodel/tree/0d6313b855dfcd09093542fde1dc6c3f199bea1a/examples/speculative/eagle4) | 4,096 | 1 per stage | 1 | 0.0001 then 0.001 |
| [P-EAGLE](https://huggingface.co/inference-optimization/Qwen3-8B-speculators.peagle-qwen3arch-ckpt4/tree/8132772cc7717108ad12b111351bd5e684dbaaac) | 8,192 | 5 | 2 | 0.0006 |

Compact starts with the DSpine architecture. Initial seeds 43 and 42 give us two independent initializations with the same example order. Any early difference measures training variability. The DSpine implementation computes its alignment coefficient per conversation. The EAGLE-4 implementation trains the draft first, then freezes it while fitting the candidate head. P-EAGLE uses Qwen3 attention and a 32,000-token output vocabulary selected from training replies.

The project uses the DeepSpec optimizer with 4% warmup, cosine decay, zero weight decay and gradient clipping at 1. The EAGLE-4 and P-EAGLE update sizes are local choices. The DSpine paper reports its schedule on ShareGPT. Our experiments use Open-PerfectBlend and independently generated answers. The first GPU run must establish memory use and training speed for each implementation.

### Submit a new comparison on Insomnia

1. From a fixed checkout, set the training root and the directory containing the verified `reference` data and `reply-counts.json` from the CPU workflow above. Create one private output directory for the comparison.

```bash
set -eu
umask 077
export T="/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203"
export SRC="${HPML_SHARED:?Set HPML_SHARED to the existing dataset directory}"
export HPML_REVISION=$(git rev-parse HEAD)
export P=$(mktemp -d "$HOME/hpml-comparison.XXXXXXXX")
log="$P/%x-%j.log"
```

2. On the cluster, verify the pinned DeepSpec and Speculators checkouts under `$T/sources`. Run the tests with the installed training environment.

```bash
PYTHONPATH="$T/sources/deepspec:$T/sources/speculators/src" OMP_NUM_THREADS=1 \
  "$T/envs/baselines-torch291-cu126/bin/python" -B -m unittest discover -s tests -p 'test_l40s_*.py'
```

3. Submit the two CPU jobs, then submit each training job once. Slurm releases the GPUs for scheduling after the data checks pass.

```bash
selection=$(sbatch --parsable --output="$log" training/reuse/l40s_inputs.sbatch)
inputs=$(sbatch --parsable --output="$log" --dependency=afterok:"$selection" training/reuse/l40s_tokens.sbatch)
for model in compact dspine dspark eagle3 eagle4 peagle; do
    sbatch --parsable --job-name="hpml-2L-$model" --output="$log" \
      --dependency=afterok:"$inputs" training/reuse/l40s_train.sbatch "$model"
done
```

4. After preparation finishes, check `$P/inputs/manifest.json` for each method's reply count. Use `squeue --me --start` for the current scheduler estimates. Each job reports its first long-context backward pass and peak memory on each GPU. The optimizer also allocates memory during the first update.

5. Under `$P/runs/<model>/<stage>`, read `progress.jsonl` for the time per completed update and projected active hours for that stage. Queue delays and interruptions extend elapsed time. The trainer saves `latest.pt` after the first update, at epoch boundaries and about every 30 minutes. A scheduled time warning triggers a checkpoint and a requeue request when the allocation has completed an update. An error stops the run. After a failure, check the log and job state before resuming the same revision and inputs. The final `complete.json` records the checksum of `trained.pt`. Inference speed and answer quality require separate measurements.

## Verify speed, cost and answer quality on matched requests

The controlled runs use one frozen Qwen3-8B target and one physical GPU for every comparison within a panel. The math panel contains 24 development questions from positions 8 through 31 of the screened GSM8K panel. The mixed panel contains three prompts from each of ten sources. Both panels allow 2,048 output tokens. Each method runs twice with reversed order after warmup. Record the GPU model and UUID in each run. Keep measurements from different GPUs separate.

1. Follow [Run and verify](#run-and-verify) with a private directory in place of `$study` for staging source and logs. Include `training tests tools` in the archive. Set `private` to the absolute parent of `source`, `runs` and `logs`. Keep the teacher, peers and environments under the original training root. Set `panel` to the folder from job 14372867 and `match` to the directory with the two fixed Compact checkpoints. Set `HPML_REFERENCE` to the original A6000 run from job 14404329. Keep generated tokens, hidden states and job logs private.

```bash
umask 077
export HPML_VERIFIED_ROOT="$private"
export HPML_REFERENCE
mkdir -p "$private"/{logs,runs,build}
cd "$private/source/$REUSE_COMMIT"
sha256sum --check --quiet release.sha256
log="$private/logs/%x-%j.log"
```

2. For native SGLang on H100, build the Hopper wheel on a CPU node. Check the embedded SM90 image and plugin registration before launching any native comparison. For a development GPU, use the matching SM86 or SM89 build from the earlier setup. The directory name alone cannot establish device compatibility.

```bash
build=$(sbatch --parsable --output="$log" --job-name=hpml-sgl-hopper \
    training/reuse/build_native.sbatch --hopper "$private/build")
hopper="$private/build/wheel-$build"
sbatch --parsable --dependency="afterok:$build" --kill-on-invalid-dep=yes --output="$log" \
    training/reuse/check_plugin.sbatch "$hopper" --hopper
```

3. For each hardware cohort, set `kernel` to the checked wheel directory and select the corresponding resource request below. Submit the three independent jobs from the release directory. Each run writes to a separate job directory. Use the actual start and finish times from Slurm for the allocation record.

```bash
case "$cohort" in
  development) card=(--gres=gpu:1 --constraint='A6000|l40|l40s') ;;
  h100) card=(--gres=gpu:h100:1 --constraint=h100) ;;
  *) exit 2 ;;
esac
sbatch --parsable "${card[@]}" --output="$log" --job-name=hpml-q-drift \
    training/reuse/native.sbatch --quality dspine-depth 24 "$panel" "$kernel"
sbatch --parsable "${card[@]}" --output="$log" --job-name=hpml-p1-matched \
    training/reuse/verified.sbatch p1 "$panel" "$private" "$match" both
sbatch --parsable "${card[@]}" --output="$log" --job-name=hpml-p2-depth --time=03:30:00 \
    training/reuse/verified.sbatch p2 "$panel" "$private" "$kernel" both
```

4. After the [dense retrieval runs](#train-the-dense-retrieval-pair-for-a-full-pass) pass the exposure checks, set `dense` to the parent of the training revision directory. Submit the six-model comparison on each GPU type using the same checkpoints. Keep any independent training replications in a separate root.

```bash
sbatch --parsable "${card[@]}" --output="$log" --job-name=hpml-p3-six \
    training/reuse/verified.sbatch p3 "$panel" "$private" "$dense" both
```

### Interpret the comparisons

- **Q** reconstructs 28 distinct divergence points, 28 preceding agreements and five controls from identical answers. The test checks the serial and tree logits, cached keys and values, sibling visibility and independent linear paths. For question 4187, forced continuations isolate the effect of each disputed token under fresh prefill. An FP32 replay of the BF16 weights measures sensitivity to arithmetic. A fresh prefix can have a different numerical history from the original generation. Check the native reproduction and logging flags before interpreting the scores.
- **P1** compares the locally trained DSpark and DFlash models with fixed Compact checkpoints at 2,304 and 4,608 updates. A seven-token chain separates proposal quality from tree search. The second Compact checkpoint matches the reference runs in reply exposure. The optimizers and batch sizes differ. The additional tree and history treatments measure how much each change contributes to the same model.
- **P2** uses released DSpine weights. It varies depth, verification width and selection. The chain, four-parent search and global search share transition scores for each depth. A separate optimized chain measures attainable speed. The two cuts of the 31-position prediction keep proposal width fixed. The four-parent control tests a selection rule from TreeSpark. Reproducing its model also requires its training method.
- **P3** crosses 64 or 512 starts per reply with the base model, retrieval of earlier states and a parameter-matched transformation of the current query. Compare each retrieval arm against both controls with the same chain or tree. The interaction measures how the retrieval effect changes with training density.

Read `score.json` before using `totals.csv` and `comparisons.csv`. A failed controlled check requires investigation. The scorer reserves exact speedup for matching outputs across both methods and their own reference systems. It pairs repetitions by prompt and draws 10,000 bootstrap samples within length quartile or mixed source. The intervals describe variation across these prompts. The scored cost divides the full elapsed GPU time, including failed answers, by the number of correct answers. The mixed panel measures speed and stopping behavior. Its answer quality requires separate evaluation.

### Test the value of one additional match

1. On a CPU node with the pinned environment, pass the four fixed score directories in order. The first two contain DSpine trajectories. The last two contain DSpark trajectories. Check their input hashes before interpreting the table.

```bash
python -B -m training.reuse.leaf_value "$dspine10" "$dspine20" "$dspark10" "$dspark20" \
    > "$private/edits.csv"
```

2. For each prompt, compare the original call count with two policies that can see the answer. One always takes the longest attainable step. The other minimizes calls to the end by solving the suffix recurrence at every prefix. Both allow one leaf substitution per step in a 31-node tree. The columns beginning with `add_` and `drop_` change a single decision on the original path and then resume the baseline. These effects can overlap. Use the suffix recurrence to estimate the effect of changing every decision. The replay counts target calls through the 128-token limit. Timing a deployable policy requires a separate experiment.

3. To fit a predictor on separate Qwen trajectories, freeze the 512 training prompts and 128 validation prompts before generation. Run the eight CPU shards from one revision. Each shard contains 64 training examples and 16 validation examples. The capture preserves committed states and the final hidden vector used to score the next token. Reserve future tokens for supervision and evaluation.

```bash
states="$private/greedy/$REUSE_COMMIT"
mkdir -p "$private/greedy"
split=$(sbatch --parsable --output="$log" --job-name=hpml-p5-split \
    training/reuse/greedy_states.sbatch "$states")
sbatch --parsable --array=0-7%4 --dependency="afterok:$split" --kill-on-invalid-dep=yes \
    --output="$private/logs/%x-%A-%a.log" --job-name=hpml-p5-cpu \
    training/reuse/greedy_states.sbatch "$states"
```

### Separate future work from the choice of starting tree

A learned policy can beat the original search by correcting an overly confident ranking. To measure the additional effect of predicting future work, compare each learned policy with the same starting tree. Use all four rankings from [the earlier comparison](#bound-the-benefit-of-choosing-a-path-differently). Each rule builds its own 31-node tree before a predictor considers an edit.

1. On an allocated CPU node, set the four score directories as described above. Run the following command from the pinned source directory.

```bash
python -B -m training.reuse.leaf_prediction --all-rankings \
    "$dspine10" "$dspine20" "$dspark10" "$dspark20" > "$private/policies.csv"
```

2. Check the 2,400 rows against four model and depth combinations, four rankings, 30 prompts and five policies. Each fit holds out all three prompts from one source. Group the two policies in each comparison by the same prompt. The predictor can exchange one of the eight lowest ranked leaves for one of 32 possible new children. Each child must retain its parent.
3. Compare `future` with `length` to isolate the value of a longer match. Both estimate the probability of reaching a branch. The length policy gives each extra match equal value. The future policy estimates how many subsequent calls a match saves. The `depth` control uses an average for each position. The `shuffled` control permutes savings within positions before fitting.
4. For a time estimate, include the cost of the changed first call. If an edit changes the next prefix from $a$ to $b$, the saving is $c_{original}-c_{edit}+C(a)-C(b)$. Here $C$ is the time to finish under the original policy. An identical committed prefix and persistent state imply equal future cost. The CPU study uses one unit per verification call. Timing needs an independent GPU trial.

### Rebuild Compact predictions on committed prefixes

1. After the greedy capture, use the private `states` folder from revision `cca46cebe54b5748b71cad52b0ba65ab2b4d0ae9`. Set `match` to the completed Compact run. Set `capture` to the array job ID. Each replay starts after its corresponding capture finishes successfully.

```bash
out="$private/grids/$REUSE_COMMIT/matched-4608"
mkdir -p "$private/grids/$REUSE_COMMIT"
sbatch --array=0-7%3 --dependency="aftercorr:$capture" --kill-on-invalid-dep=yes \
    --output="$private/logs/%x-%A-%a.log" \
    training/reuse/committed_grid.sbatch "$states" "$out" "$match" matched-4608
```

2. In each shard, verify the capture and grid receipts before using the scores. Each prediction sees the previous hidden states and the current token. The committed answer supplies the labels after prediction. The primary replay evaluates one prefix at a time using the serving window. Separate counters record how batching changes scores, candidates, tree paths, verified progress and total calls.

### Replay complete answers and compare them with short prefixes

1. Set `match` to the directory containing `fixed-4608.pt` from the matched Compact training run. Set the remaining paths as in the [matched comparison](#verify-speed-cost-and-answer-quality-on-matched-requests). Submit the six CPU shards.

```bash
mkdir -p "$private/math-grid"
sbatch --parsable --array=0-5%4 --output="$private/logs/%x-%A-%a.log" \
    training/reuse/full_grid.sbatch "$HPML_REFERENCE" "$panel" "$match" "$private/math-grid"
```

2. Verify that all 24 answers end with a stop token and contain 7,581 tokens in total. Count the positions where the CPU would choose a different token from the recorded A6000 output. The original tokens determine every subsequent prefix.
3. For DSpine, compare the precomputed calls with a fresh replay that updates the draft cache after each verification. Each ranking follows its own sequence of accepted tokens. Compare changes in scores, candidate lists, selected trees and the number of tokens confirmed. A change in the visited prefixes limits what the fixed table can establish about the live policy.
4. For each answer, compare the first 128 tokens with the entire response. Use a declared cap of 2,048 tokens for the complete response. The algorithm learns the stopping position only when Qwen produces the stop token.

### Measure the call savings of branch edits

1. Use the full math tables from revision `ce64e27fbc` and the matched Compact tables from `3c24f5edb8`. Set `math_array` and `compact_array` to their respective job IDs. Set `math_tables` to the directory containing the six math shards. Set `compact_tables` to the directory containing the eight Compact shards.

```bash
sbatch --output="$log" --dependency="afterok:$math_array" --kill-on-invalid-dep=yes \
    training/reuse/route_inputs.sbatch math "$math_tables" "$private/results-routes" "$HPML_REFERENCE" "$panel"
sbatch --output="$log" --dependency="afterok:$compact_array" --kill-on-invalid-dep=yes \
    training/reuse/route_inputs.sbatch compact "$compact_tables" "$private/results-routes" "$states"
```

2. Read the receipts in `complete.json`. Each program verifies the capture hashes and reconstructs the correct candidate at every position. Compare DSpine’s live and stored advances before interpreting the branch results.
3. For the math study, hold out one question-length quartile at a time. Train each rule on the other 18 questions. Repeat the experiment with the first 128 tokens and with the entire answer. For the separate Compact study, fit the predictors on 512 replies and evaluate the same rules on 128 validation replies. Each reply that stops at the first token contributes zero verification calls.
4. For each training split, choose the ranking with the fewest aggregate calls. Use the registered order to resolve ties. In `comparisons.csv`, read the `selected` rows first. Compare the future policy with the length policy and the fixed tree. A positive percentage means fewer calls. The intervals use 10,000 paired draws within each question-length quartile or prompt source. The intervals condition on the fitted rules.
5. Check `policies.csv` for gains and losses at individual prompts. Follow the prefixes visited after each change. For an edited round at position $i$ that reaches $j$, the saving is $V(i)-1-V(j)$, where $V$ counts calls under the fixed ranking. Adjacent terms cancel along the edited route. The sum must equal the change in total calls. The fields `saved_calls` and `extra_calls` give this decomposition. The older fields `saved` and `harmed` count single interventions along the original route.
6. Use `limits.csv` for the ordinary chain and bounds that depend on knowing the answer. A policy that reduces verification calls also needs a GPU experiment measuring the cost of its decisions.

### Compare tree widths with four concurrent requests

1. Include `measurements/results/qwen3-draft-reuse` in the source archive. The regression tests reproduce the published two-slot comparison using the original math and mixed prompt files.
2. With the same paths as in the branch study, submit the following CPU runs. The first experiment allocates rows in blocks of eight. The second restricts each round to the uniform widths that the GPU verifier supports. Each width includes one row for the current token.

```bash
for mode in 1 2; do
    sbatch --export=ALL,HPML_QUARTETS="$mode" --output="$log" training/reuse/route_inputs.sbatch \
        math "$math_tables" "$private/by-width-$mode" "$HPML_REFERENCE" "$panel"
    sbatch --export=ALL,HPML_QUARTETS="$mode" --output="$log" training/reuse/route_inputs.sbatch \
        compact "$compact_tables" "$private/by-width-$mode" "$states"
done
sbatch --export=ALL,HPML_QUARTETS=3 --output="$log" training/reuse/route_inputs.sbatch \
    math "$math_tables" "$private/admission" "$HPML_REFERENCE" "$panel"
```

3. In `groups.csv`, compare the completion round for each request with the final round for the group. In `pairs.csv`, compare rounds, active requests summed over rounds and total verification rows. A policy can lower the round count while increasing the work in each round.
4. In `admission.csv`, start with `reverse=0` and `first=0`. The 24 answers arrive in waves of four, eight, 12 or 24. Each free slot takes the next waiting request immediately. The simulation starts a new wave when the prior wave finishes. Compare the 12 rotations and reversals as a sensitivity check. Each order uses the same 24 answers.
5. Interpret `wait` and `completion` as sums of round numbers relative to arrival. GPU measurements determine how changes in the work per round and time to process each prompt affect elapsed time.

### Estimate how much one extra token can change the remaining calls

1. Use the full math and Compact grids from the preceding study. Stage revision `f563b797514a99954c2429aeea669297e5a85742` with the verification instructions. Set `states` to the original directory of Qwen captures and `log` to the private Slurm log pattern.

```bash
for set in math compact; do
    case "$set" in
        math) inputs=(math "$math_tables" "$private/recovery-value" "$HPML_REFERENCE" "$panel") ;;
        compact) inputs=(compact "$compact_tables" "$private/recovery-value" "$states") ;;
    esac
    sbatch --parsable --export=ALL,HPML_ANALYSIS=recovery --output="$log" \
        training/reuse/route_inputs.sbatch "${inputs[@]}"
done
```

2. Check the four file hashes against `complete.json`. Keep `cases.csv` and `trajectories.csv` private. The latter stores the advance and type of miss at every possible start. The first 512 Compact replies supply the training labels. The next 128 support development comparisons.
3. In `totals.csv`, start with the 31-node tree and the longest available horizon. The four exit counts must sum to `base`. For each kind of miss, the isolated savings, ties and increases must sum to that kind's count.
4. In `effects.csv`, compare `absent_25`, `pruned_25` and `both_25`. Each case allows an independent 25% chance of advancing one additional token at the specified misses. The recurrence follows the actual successor after every decision. The `minimum` row uses the known answer to choose the best of the two available advances.

### Form the 16-token shortlist from a larger pool

1. In the staged CPU release, set `states`, `grids`, `match`, `private` and `log` as in the previous Compact replay. The original run uses the following private inputs. The first command selects shard 0, which contains 64 training replies.

```bash
states="$private/greedy/cca46cebe54b5748b71cad52b0ba65ab2b4d0ae9"
grids="$private/grids/3c24f5edb87e320ceff642f80f758a6807a2d427/matched-4608"
cd "$private/source/9b8f7ace7b64cb04ce0bb4bb550b6e37184ad596"
sbatch --parsable --output="$log" --nodelist=ins042 training/reuse/pool_run.sbatch \
    "$states" "$grids" "$match" 0 "$private/pool"
```

2. Compare the recursive control with the original parallel rule. Both use the same prediction scores. The recursive rule updates each position using the corrected winner of the preceding position. The parallel rule uses the preceding position's winner before correction. Both score the final branches using their own parents.
3. For the remaining methods, start with 64 candidates per position using the uncorrected scores. Score all transitions between adjacent lists. At the first position the confirmed token supplies the parent. The `wide` rule allows all 64 candidates to enter the 31-node search. The other rules keep 16 candidates per position.
4. Compare the three ways to keep 16 tokens. The `base` rule uses uncorrected scores. The `greedy` rule uses the scores conditional on the best path found by taking one local step at a time. The `marginal` rule adds each token's probability over all possible preceding paths in the pool. If the probability of reaching parent `u` is `p(u)`, token `v` receives the sum of `p(u) p(v | u)` over parents.
5. For each reduced list, compare two ways to score the final edges. Each name ending in `_mass` keeps each edge's probability among all 64 successors of that parent. The other rule normalizes the 16 surviving probabilities to sum to one. A parent whose list discarded several strong successors can look more promising after this normalization.
6. In `totals.csv`, compare total calls along each method's own path. The columns `returns` and `gains` track a narrower question. Consider a different recorded predecessor followed by a token that the recursive list omits. Count how often the new list recovers that token and how often verification advances farther. The diagnostic supplies the recorded predecessor only to measure the original rule's sensitivity. The candidate rules use the confirmed prefix alone.
7. In the directory that contains `paths.jsonl`, run the following check with release `13654dc` on the Python path. The two additional comparisons hold the probability convention or the shortlist fixed. The study resamples whole replies within each source.

```python
from pathlib import Path
import json
from training.reuse.pool_run import statistics

rows = [json.loads(s) for s in Path("paths.jsonl").read_text().splitlines()]
_, pairs, _ = statistics(rows, controls=("greedy_mass", "marginal"))
for pair in pairs:
    if pair["policy"] == "marginal_mass":
        print(pair)
```

### Compare parallel estimates of the preceding token

Compact uses seven prediction positions. Its recursive implementation chooses a preceding token, applies a learned correction across 151,936 tokens and repeats the calculation for the next position. A different implementation can form a small provisional grid at all seven positions and project seven predecessor estimates through the correction matrix in one operation.

The provisional grid uses the 16 highest base scores at each position. The first parent is the confirmed token. At every later position Compact uses the code for the previous token. The four estimates below use the same final scoring operations.

| Rule | Predecessor estimate |
| --- | --- |
| `independent_top` | Use the previous position's top base score. |
| `independent_mean` | Average the codes using the previous position's normalized base scores. |
| `path` | Follow the strongest transition from each successive parent on the provisional grid. |
| `distribution` | Propagate the probabilities of all paths through the provisional grid. Average each position's codes using the resulting probabilities. |

The correction is linear in the code. Projecting an average code gives the average of the corrections before rounding. Applying a softmax after averaging the scores gives a different distribution from averaging probabilities. The averaged scores select 16 tokens from the full vocabulary. The final tree scores those tokens under each of their actual parents. Each search uses 31 nodes. The recursive implementation and the original parallel implementation retain their existing rounding rules.

**Primary comparison.** On training shards 1 through 7, compare `distribution` with `path` using the total number of Qwen calls on the same 448 replies. For each reply, follow the starts that each method actually visits. Use paired resampling within each prompt source and report the comparison with the original recursive and parallel implementations. The two independent rules separate the effects of averaging and conditioning on earlier positions. Shard 0 supports the preliminary 64-token pool experiment. Earlier training analyses used all 512 replies.

**Decision.** Hold prompt processing time fixed. Divide the control's call count by the candidate's call count. Multiplying this ratio by the control's mean time per round gives the candidate's break-even time per round. The GPU experiment must include the time needed to form the provisional grid and use the final tree. The CPU comparison can establish only the required change in round time.

1. For the 448-reply comparison, retain the same inputs and set `original` to the verified trajectories from CPU job 14457260. The array covers the seven other shards. Each task checks the original model scores and the original advance at every start.

```bash
original="$private/recovery-value/f563b797514a99954c2429aeea669297e5a85742/compact-14457260-0/trajectories.csv"
cd "$private/source/13654dcd8fba11344ec2e83c11c87f11a7bce2a3"
array=$(sbatch --parsable --nodelist=ins042 --array=1-7%2 --job-name=hpml-codes \
    --output="$log" training/reuse/pool_run.sbatch \
    "$states" "$grids" "$match" array "$private/codes" codes16-v1)
```

2. After the array succeeds, verify every trajectory against the prior CPU analysis. The original jobs are array `14457566` and analysis `14457578`. The script requires exactly 55,642 starts. A positive value in `saved_pct` means the proposed method needs fewer calls.

```bash
cd "$private/source/1c9ac66666f0d6d36a9689bd53bf5bc0f8b7c5ce"
sbatch --parsable --nodelist=ins042 --output="$log" training/reuse/pool_effects.sbatch \
    "$states" "$grids" "$original" "$private/codes" "$array" "$private/code-effects"
```

### Time the Compact shortlist methods on complete answers

The primary comparison measures GPU seconds per correct answer for `marginal_mass` against the original recursive tree. Both use the same Compact checkpoint at update 4,608, seven positions, 31 proposed nodes and the same Qwen verifier. The experiment also measures the parallel control, `greedy`, `greedy_mass`, `marginal`, `path`, `distribution` and serial Qwen. The comparisons within the 64-token pool measure how choosing and normalizing a list interact. The `path` and `distribution` rules estimate a predecessor code before a second projection into the vocabulary.

1. Use the original panel of 32 GSM8K questions and the training directory containing `fixed-4608.pt`. The experiment uses the 24 development questions after the first eight. Verify the inputs and local model on a CPU node.

```bash
cd "$private/source/bc9b6e6b005d6ea3b9c2e0f25c60fd60ce50ebc8"
sbatch --parsable --output="$log" training/reuse/pool_gpu_check.sbatch "$panel" "$match"
```

2. After the CPU check succeeds, submit both timing runs. Each job uses a single card. The scripts record the actual GPU model and device identifier.

```bash
args=(training/reuse/verified.sbatch pool31 "$panel" "$private" "$match" 24)
sbatch --parsable --output="$log" --job-name=hpml-pool-dev --time=02:00:00 \
    --constraint='A6000|l40|l40s' --gres=gpu:1 "${args[@]}"
sbatch --parsable --output="$log" --job-name=hpml-pool-h --time=01:35:00 \
    --constraint=h100 --gres=gpu:h100:1 "${args[@]}"
```

3. In `score.json`, check `controlled_pass` and the two repeats against serial Qwen before interpreting a speedup. The second repeat reverses question and method order. The scorer replays each complete tree path after timing and checks the token IDs, number of rounds and accepted tokens.
4. Report time per correct answer, number correct, tokens per second and GPU seconds per 1,000 tokens from `totals.csv`. Read the paired results in `comparisons.csv`. Keep the hardware results separate and include the proposed method's accuracy and deviations even if the timing comparison fails.
5. Use `graphs.csv` to explain timing differences. For each of two warmup prefixes, CUDA events measure 16 blocks per method with 24 draft graph replays per block. Every method occupies each position twice. The check compares graph outputs with direct execution and independently traverses each tree on the CPU. The graph timings exclude Qwen verification, copying inputs into the graph and committing accepted tokens. The complete request measurements include this work.

The original GPU runs, `14457629` and `14457630`, used the same commands with `--dependency=afterok:14457601 --kill-on-invalid-dep=yes`. Slurm releases both jobs when the CPU verification succeeds.

### Test the same shortlist on complete DSpine and Compact answers

1. Use the 24 frozen development answers and the original CPU tables. Stage the transfer release, then submit six CPU tasks. The original array was `14457650`. Each task verifies its input checksums and recomputes Qwen's hidden states from the recorded tokens. It checks every difference between Qwen's CPU prediction and the original A6000 output.

```bash
math="$private/math-grid/ce64e27fbcdf90ae10d39e65b8b5f479eadbee60"
cd "$private/source/6cb35ac15474d477c75844a62fa31c0c4bbfc18a"
sbatch --parsable --constraint=mem1024 --array=0-5%3 --output="$private/logs/%x-%A-%a.log" \
    training/reuse/pool_math.sbatch "$HPML_REFERENCE" "$panel" "$match" "$math" "$private/pool-math"
```

2. Compare `marginal_mass` with `original` for DSpine and `recursive` for Compact. Each method has 31 candidate nodes. DSpine predicts up to 31 positions and Compact predicts up to seven. Count the calls each method makes on its own path. Compare `marginal` with `marginal_mass` to test the effect of keeping the original probability of each selected edge.
3. At the union of starts visited by the methods, check the original candidate IDs and conditional log probabilities against the archived tables. The DSpine runner updates its cache between these starts. The new lists use the same hidden states and the same feature correction as the original model. The `base` control extracts the original 16 tokens from the wider pool. The `widened_rounding` count records changes in the resulting normalized log probabilities.
4. Keep timing and quality conclusions separate. The replay fixes the answer and measures call counts. Generating new answers on a GPU measures the full cost and checks accuracy.

5. While the array runs, queue the analysis. After all six tasks finish, the analysis verifies their checksums and reconstructs both original paths. The comparison uses the saved trajectories from job 14457259. The replay must reproduce the 454 DSpine calls and 1,895 Compact calls, including each starting position and reason for stopping. Set `array_id` to the number returned by the array submission.

```bash
cd "$private/source/ff81d0cb44dbc3e11269e4da0c5978aa63f4831c"
runs="$private/pool-math/6cb35ac15474d477c75844a62fa31c0c4bbfc18a/$array_id"
paths="$private/recovery-value/f563b797514a99954c2429aeea669297e5a85742/math-14457259-0/trajectories.csv"
sbatch --parsable --output="$log" --dependency="afterok:$array_id" --kill-on-invalid-dep=yes \
    training/reuse/pool_math_effects.sbatch "$math" "$runs" "$paths" "$array_id" "$private/pool-math-effects"
```

6. Read the two primary rows of `comparisons.csv` first. Each row compares the shared selection rule against one drafter's original method. The paired intervals resample questions within length quartiles. The columns `omit_low` and `omit_high` report the range of effects after removing each question in turn. Check `totals.csv` to see whether changes in call count coincide with fewer missing tokens or fewer omitted branches. Each method visits its own set of starting positions.

### Test whether a common prefix leads to the same answer

1. Use the development panel, baseline run and private directories from the [matched comparison](#verify-speed-cost-and-answer-quality-on-matched-requests). Submit the two CPU checks once. For each GPU class, use the corresponding `card` array to run the last command.

```bash
sbatch --output="$log" training/reuse/cpu_quality.sbatch "$HPML_REFERENCE" "$panel" "$private/cpu-quality"
sbatch --output="$log" training/reuse/fork_cpu.sbatch "$HPML_REFERENCE" "$panel" "$private/fork-cpu"
sbatch "${card[@]}" --output="$log" training/reuse/fork_gpu.sbatch "$HPML_REFERENCE" "$panel" "$private/fork"
```

2. In the first CPU check, compare the first different decisions with preceding agreements and controls from identical answers. On question 4187, force each observed token at positions 14 and 71. Hold all supplied token IDs fixed when comparing cache schedules.
3. In the second CPU check, run 12 BF16 continuations. The incremental schedule adds the supplied answer one token at a time after the prompt. The combined schedule processes the prompt and supplied answer together. The split schedule processes all except the final supplied token together, then adds that token alone.
4. Compare the stored keys and values at earlier positions across schedules. The incremental and split schedules both process the last token alone. Differences between these schedules reveal whether the history changes when the last query has the same width. Record the first divergent prediction, score gaps and final grade separately.
5. On each GPU, ordinary Qwen repeats all 12 interventions at two arithmetic precisions. The second repeat reverses the order. Check all 48 continuations for reproducibility. The FP32 control converts the same BF16 weights to FP32. The experiment measures arithmetic sensitivity within Transformers. Attribution to an individual serving engine also requires its native replay.

6. To isolate prompt width, set `schedules` to the CPU output of job 14455737. Run the seven controls on the same CPU type with 16 threads. After verifying the receipt, set `width` to that output directory. For the recorded data, use the output of job 14455870.
7. To test whether a single token changes the grade, preserve each incoming state and force both alternatives at position 47. Repeat at position 71 on the same supplied history for all runs. The check reproduces the free decisions through position 46 and both original continuations.
8. Set `pilot` to the original CPU output from job 14455359. For the eight crossed interventions, set `choices` to the output directory from job 14455926. Export the four [numerical comparisons](../../measurements/results/qwen3-draft-reuse/README.md#what-changed-qwens-answer-on-the-cpu) to a fresh directory.

```bash
sbatch --output="$log" training/reuse/prompt_width.sbatch "$HPML_REFERENCE" "$panel" "$schedules" "$private/prompt-width"
sbatch --output="$log" training/reuse/forced_choice.sbatch "$HPML_REFERENCE" "$panel" "$schedules" "$width" "$private/forced-choice"
mkdir "$private/quality-export"
python -B -m training.reuse.quality_export "$pilot" "$schedules" "$width" "$private/quality-export" --choices "$choices"
```

### Separate depth and search on recorded answers

1. To reproduce the two CPU studies of verification depth, follow the [branch comparison](#measure-the-call-savings-of-branch-edits). Use the same arguments with `training/reuse/depth_pairs.sbatch` and a separate output directory. The math study uses the first 7, 15, 23 or 31 rows of each DSpine computation. It measures the effect of restricting search to those rows. Computing each shorter proposal separately requires the P2 timing experiment.
2. Read `changes-summary.csv` for the effects of alternative branches and longer proposals. The ratio `break_even_ratio` divides reference calls by proposed calls. With equal prompt preparation time, a method that reduces calls by 20% can take up to 1.25 times as long per call before the two methods tie. Use actual mean call times for the entire trajectory, including drafting and verification.
3. Read `ceilings-summary.csv` for Compact. At any prefix where all seven predictions match, the calculation permits zero through eight additional matches with knowledge of the answer. All shorter matches stay fixed. The `full_tail` row always takes the largest step. The `ideal` row minimizes calls to the end. Both ignore extra computation and competition for tree slots. Changes to the first seven predictions fall outside this bound.
4. To check all six local chains on the 24 original answers, submit the following CPU array. Each method follows its own verification steps, then makes proposals every 16 positions for a comparison at identical starts. The logged departures count decisions where the CPU version of Qwen prefers another token. Each replay retains the original A6000 answer.

```bash
mkdir -p "$private/matched-calls"
sbatch --array=0-5%3 --output="$private/logs/%x-%A-%a.log" \
    training/reuse/matched_calls.sbatch "$HPML_REFERENCE" "$panel" "$match" "$private/matched-calls"
```

5. After the six shards complete, set `chains` to the directory containing all six parts. Use the paired analysis to reconstruct every match from the original answers. Compare full-vocabulary chains on their own paths, then inspect the match counts at shared starts. The 15 pairwise comparisons use 10,000 bootstrap draws of whole questions within each length quartile. The intervals describe variation within this development panel.
6. To check the local models against the DeepSpec evaluator, run the second command on one CPU worker. The check uses the first question in each of the four length quartiles. It includes the released DSpark and DeepSpec DFlash weights as additional controls. Check overlap in visited positions before interpreting differences in token choices.

```bash
sbatch --output="$log" training/reuse/matched_pairs.sbatch "$HPML_REFERENCE" "$panel" "$match" "$chains" "$private/local-pairs"
sbatch --output="$log" training/reuse/local_reference.sbatch "$HPML_REFERENCE" "$panel" "$private/local-native"
```

### Separate DSpine proposal length from the ranking of paths

1. Stage the source releases using the [matched comparison setup](#verify-speed-cost-and-answer-quality-on-matched-requests). Set `mixed` to the directory `offline/9ff888c55b8e7cc5ace44ad09d8cd0fd141329c1/14371660-0` under the original study. Keep the 30 mixed replies and the first 128 tokens of every GSM8K reply fixed across methods. Twenty mixed replies and all 24 math replies reach that limit. Each task computes the 15-position and 31-position proposals separately from the same prefix.

```bash
grid_rev=00b2fd1ee42d53f1fe26fcfbc34b5bc5f6a2c31c
cd "$private/source/$grid_rev"
grid_job=$(sbatch --parsable --array=0-5%3 --output="$private/logs/%x-%A-%a.log" \
    training/reuse/scale_grid.sbatch "$HPML_REFERENCE" "$mixed" "$private/scale-grid")
cd "$private/source/c170c177dcd1d2ef0246fac9187126215aed0f5f"
sbatch --parsable --output="$log" --dependency="afterok:$grid_job" --kill-on-invalid-dep=yes \
    training/reuse/scale_effects.sbatch "$HPML_REFERENCE" "$mixed" \
    "$private/scale-grid/$grid_rev/$grid_job" "$private/scale-summary"
```

2. In `pairs.csv`, the first number gives the number of positions DSpine computes. The second gives the maximum depth that tree search can use. Compare `15-15-original` with `31-15-original` to measure how the longer computation changes the first 15 predictions. Compare `31-15-original` with `31-31-original` to measure how often deeper paths save calls. All trees have 31 candidate nodes. Each chain follows a single path.
3. At a fixed depth, compare `original` with `half`. The second rule divides the draft logits by two before normalizing each parent's probabilities over its 16 candidates. The change gives competing tokens more weight. The paired intervals resample whole prompts within source or length quartile. The extra mixed intervals resample sources with all three of their prompts together.
4. On each GPU type, run the following comparison on all 24 complete math questions. The timing experiment uses the same 31-position proposal for the search comparisons. It halves the logits over positions 1 to 15, positions 16 to 31, or both. The direct chains provide separate timing references at lengths 15 and 31.

```bash
cd "$private/source/a01724e9b9925bf3cb25957a1df64b2b2d389631"
common=(--parsable --mem=48G --output="$log" --requeue --open-mode=append)
run=(training/reuse/native.sbatch --verification rank31 depth 24 "$panel")
sbatch "${common[@]}" --job-name=hpml-rank31-dev --partition=burst --qos=burst \
    --constraint='A6000|l40|l40s' --time=01:18:00 "${run[@]}"
sbatch "${common[@]}" --job-name=hpml-rank31-h --partition=short --qos=free \
    --constraint=h100 --gres=gpu:h100:1 --time=01:08:00 "${run[@]}"
```

### Select a tree from feedback on the current answer

DSpine's original scores and halved scores produce two trees from one proposal. Each tree has 31 nodes. A serving implementation would send one tree to Qwen and retain the other tree's token IDs and parent links. The CPU study replays that choice at each visited position on a fixed greedy answer. The primary comparisons use DSpine at depth 31 on 30 mixed responses capped at 128 tokens and on 24 complete math answers. We report the two groups separately.

1. Use the [scale study](#separate-dspine-proposal-length-from-the-ranking-of-paths) and the [complete math tables](#replay-complete-answers-and-compare-them-with-short-prefixes). Set `mixed` to the earlier 20 mixed answers and `grid_job` to the completed scale array. Stage the checked source and submit a single CPU analysis. The original scale array was `14456215`.

```bash
cd "$private/source/f37644cf5344e6a1969c8ddb3e2c8b8bc2a49e00"
grids="$private/scale-grid/00b2fd1ee42d53f1fe26fcfbc34b5bc5f6a2c31c/$grid_job"
math="$private/math-grid/ce64e27fbcdf90ae10d39e65b8b5f479eadbee60"
sbatch --parsable --output="$log" training/reuse/feedback.sbatch \
    "$panel" "$HPML_REFERENCE" "$mixed" "$grids" "$math" "$private/feedback"
```

2. Read the `credit` rows against both `original` and `half` in `pairs.csv`. The `credit` policy begins every request with the original ranking. Suppose Qwen accepts two proposed tokens and supplies a third. If the second tree contains all three tokens in order, the second tree could emit at least one more token whenever the reply continues. The rule records this difference immediately. As Qwen emits further tokens, the rule credits each additional match until the second path ends. The final token of an answer contributes zero additional progress because both methods must stop there.
3. Check the simpler controls. The `vote` rule counts one win per longer path. The `progress` rule favors half scores when the mean advance falls below half the maximum step. The `reverse` rule favors the tree with less accumulated progress. The `half_ties` rule changes only the choice at equal scores. The `credit` rule selects the original tree at a tie and the tree with more cumulative progress otherwise. Every policy resets between requests.
4. Read `totals.csv` for the frequency of changing rankings and the number of token differences learned in later rounds. After each reply, the analysis independently checks the accumulated progress difference at the visited starts. Each policy can reach a different sequence of starts. For each step, the analysis counts how many calls the original policy needs from both endpoints. The difference after charging one call contributes to `saved` or `added`.
5. Treat `hindsight` and `stop_early` as lower bounds on calls under two separate restrictions. The first can choose either tree with the full answer known. The second can end each original verification early after at least one token. The `stop_one` control shortens each nonterminal step by one whenever possible. The runtime value of any improvement depends on the cost of building and tracking the second tree. A gain in calls alone supports further timing work.

The paired intervals resample questions within length quartiles and mixed prompts within source. The mixed table also resamples whole sources. The shorter math answers reuse the same prompts as the full answers. These comparisons guide development. The independent evaluation remains separate.

## Train the dense retrieval pair for a full pass

For a matched test of retrieval, vary the number of training starts and the information available to the drafter. The dense run samples up to 512 starts per reply. Both models use the same trainable parameters. The `same-row` variant reads earlier Qwen states and the `adapter` variant applies the extra parameters to the current query. Compare both with the plain 512-start model and the three corresponding 64-start runs.

1. For the registered comparison, stage training revision `00e370071a67a9b607a9a2fdb9e9bc922e4e5c37` with the [release instructions](#run-and-verify). Set `features` to the validation folder from job 14371435. Verify the training inputs and set `study` to the training root's `research-reuse-dec12` directory. Use a separate training root for an independent replication so that the runs have distinct checkpoints.
2. Submit the two variants independently. Set `card` to the corresponding [resource request](#verify-speed-cost-and-answer-quality-on-matched-requests) for this run. Record each allocation's physical device from its run receipt. A scheduled warning saves progress before the job requests another allocation.

```bash
for rule in same-row adapter; do
    sbatch --parsable --requeue --open-mode=append --partition=short --qos=free "${card[@]}" \
        --output="$study/logs/%x-%j.log" --job-name="hpml-dense-$rule" \
        training/reuse/overlap.sbatch --dense-continuation "$rule" "$features"
done
```

3. Check the final receipt against 2,304 updates, 7,639,710 starts, 53,198,004 supervised positions and 28,875,903 input tokens. Use `fixed-2304.pt` for both models. The validation-selected weights answer a separate question.
4. Use one device for all six inference comparisons. Measure retrieval against its parameter control at 512 starts and report how the difference changes at 64 starts. Keep changes in training hardware separate from the inference results.

## Expand Compact from seven to fifteen positions

The seven learned position vectors share information through attention. Adding eight vectors changes that computation even before training starts. The nested mask lets the first seven queries attend to the same history and the same seven queries as before. Positions eight through fifteen can use all fifteen queries. Each mixer applies this rule. The later queries see the committed text and learned vectors. The answer labels enter only during scoring.

### Test the first seven predictions

1. Use the release procedure in [Run and verify](#run-and-verify) to stage revision `5ecbe5a8635c3bd53b53a03cb6f8e2823a205a43`. Set `match` to the completed Compact exposure comparison and `features` to the frozen validation features from job 14371435. Use a private directory for the results.

```bash
sbatch --output="$log" training/reuse/horizon_probe.sbatch "$match" "$features" "$private/horizon-check"
```

2. Compare the original seven positions with two 15-position copies. The two copies have identical parameters. One uses unrestricted attention and the other applies the nested mask. Multiply the new position vectors by $-7$ in a third copy to test whether the first seven predictions can depend on those vectors.
3. From a checkout containing the export utility, reproduce the [paired comparison](../../measurements/results/qwen3-draft-reuse/compact-horizon-14455830.csv). Set `run` to the output directory for job 14455830. The utility verifies the source hashes. The CSV includes every window and omits token IDs and prompt text.

```bash
python -B -m training.reuse.horizon_export "$run" > "$private/horizon.csv"
cmp "$private/horizon.csv" measurements/results/qwen3-draft-reuse/compact-horizon-14455830.csv
python -B -m training.reuse.horizon_export "$private/horizon.csv"
```

### What the initial comparison establishes

The CPU study uses BF16 and 128 shared validation windows per checkpoint. Each window begins at a fixed location in a reply. A match counts only if every previous token from the same proposal also matches Qwen. Three windows end before the seventh token.

| Checkpoint | Consecutive matches, total | All seven correct out of 125 | Predictions changed by unrestricted expansion | Windows with a change in consecutive matches |
| --- | ---: | ---: | ---: | ---: |
| Compact after two passes | 189 | 2 | 42 | 0 |
| Compact with up to 512 starts per reply | 199 | 1 | 41 | 2 |
| Retrieval with 64 starts per reply | 178 | 2 | 41 | 2 |
| Adapter with 64 starts per reply | 150 | 2 | 18 | 0 |

The nested model preserved all 3,584 original token predictions. It also preserved their output vectors, including after perturbation. Unrestricted expansion changed 142 predictions across 48 of the 512 model and window combinations. Only four combinations changed the length of the accepted prefix. Changes after the first mismatch have no effect on a chain during that round.

The probe isolates the mask before training. Later losses can still update shared parameters. Few sampled windows reach the eighth position. Measuring the value of the extra positions requires tracing the starts that a running drafter actually visits. Timing also needs to include the cost of projecting and checking the extra positions.

### Compare two continuations from a single checkpoint

The paired run keeps the training examples and every sampled start identical. Qwen supplies both models with the same hidden states and scores. When several windows include the same position, the program computes its vocabulary scores once. This changes the size of the matrix product relative to the earlier trainer. The two arms share that computation. The baseline for the 15-position model is the continued seven-position model in the same job.

1. In the staged checkout, use a separate directory for the CPU check. Run one update of both models on the first eight training replies. The check reads the same 128 validation windows before and after the update, then saves and reloads both models.

```bash
sbatch --cpus-per-task=16 --constraint='mem512|mem1024' --output="$log" \
    training/reuse/horizon_fit.sbatch pilot matched-4608 "$match" "$features" "$private/pilot-horizons"
```

2. For the 256-update experiment, record the parent selected on development data and the digest of its weights. Set `parent` to that key. For `read-512` and `adapter-512`, supply the directory containing the dense training release as the last argument. For other parents, set `dense` to the private experiment directory. Select the same parent weights for each hardware comparison.

```bash
sbatch --gres=gpu:1 --constraint='A6000|l40|l40s' --output="$log" \
    training/reuse/horizon_fit.sbatch pair "$parent" "$match" "$features" "$private/horizons" "$dense"
sbatch --gres=gpu:h100:1 --constraint=h100 --output="$log" \
    training/reuse/horizon_fit.sbatch pair "$parent" "$match" "$features" "$private/horizons" "$dense"
```

3. In each job, check the two models against the same 2,048 distinct training rows. The run samples up to 64 or 512 starts per row according to the parent. Each optimizer starts fresh, clips the gradient norm at one and uses AdamW with coefficients 0.9 and 0.95 and weight decay 0.01. The learning rate increases linearly for 16 steps to the original final rate of $4\times 10^{-5}$ and then stays fixed. Every 32 steps the checkpoint stores both models and optimizer states together. A restart on the same device class resumes the pair.
4. In `complete.json`, verify the training counts and inspect `position_norms` for the gradient on each learned position before clipping. The `new_weight` field gives the average fraction of the loss weight on positions eight through fifteen after normalizing each reply. The existing loss gives those positions 5.02% when all labels are valid and every preceding prediction by Qwen agrees with the reply. Early disagreements and short replies can reduce that fraction.
5. For the original seven positions, compare `seven`, `fifteen` and `cropped` on the validation windows. The last two share the longer model’s trained weights. The cropped version keeps only its first seven positions. Compare these same three systems on complete answers with each search policy. A gain for the cropped version measures the effect on inherited predictions. The full version must also recover the cost of computing and verifying the extra positions.

## Compare Compact with the first DSpark and DFlash runs on H100

This experiment trains the two-layer Compact model from scratch with the early-token objective. The [earlier RTX A6000 comparison](../../measurements/results/qwen3-draft-reuse/a6000-14372475.csv) tested branching with the same weights as the original chain. The new experiment keeps that architecture and objective while matching the two passes of data used for our local DSpark and DFlash exports.

### How the comparison works

The source pool contains 18,618 training replies. Each pass keeps the first 18,432 replies from a permutation of the eligible rows. The first pass uses seed 42 and the second uses seed 43. Across both passes, the models see 18,614 distinct replies and process 36,864 replies including the second visits. The comparison also uses the same 128 validation replies.

The checker reconstructs the order from the original code and compares token counts with each of the 72 recorded batches for each reference. The logs contain batch totals. The reconstruction supplies the individual row order. Both reference exports selected their second checkpoint.

Compact updates its weights after eight replies. Each native trainer updated after 512. Compact takes 4,608 updates with 64 warmup steps and cosine decay over the remaining steps. Each method runs on one NVIDIA H100 PCIe. The comparison matches exposure to the data, while batch size, optimizer settings, prediction targets and training work vary by method.

### Run on Insomnia

1. From the repository root, check the pinned training files and the two completed reference runs. The command reads the original records and reports the order checksum and reply counts.

```bash
export HPML_TRAIN_ROOT="/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203"
py="$HPML_TRAIN_ROOT/envs/baselines-torch291-cu126/bin/python"
"$py" -B -m training.reuse.matched_round1 --root "$HPML_TRAIN_ROOT"
```

2. In a fixed checkout, submit one Compact run with a fresh output directory. For a restart, reuse the same directory and commit after checking that the previous allocation has ended.

```bash
umask 077
export REUSE_COMMIT=$(git rev-parse HEAD)
export COMPACT_OUT=$(mktemp -d "$HOME/compact-round1.XXXXXXXX")
sbatch --output="$COMPACT_OUT/compact-%j.log" training/reuse/matched_round1.sbatch
```

3. After training, compare `fixed-4608.pt` with both second-pass reference exports for the matched exposure analysis. The file `fixed-2304.pt` preserves the first pass. The trainer also records the best validation checkpoint as `selected.pt`. Check `trained.json` for its step and both epoch checksums.

4. Measure the Compact chain and branching decoder on the same GPU and prompts as ordinary Qwen and both reference exports. Report output agreement, completed answers, throughput and GPU time per correct answer. Report training time separately.

### Test the effect of update frequency within Compact

The [matched comparison](#compare-compact-with-the-first-dspark-and-dflash-runs-on-h100) gives each model the same replies. Compact makes 64 updates during each group of 512 replies. The original local DSpark and DFlash runs make one. The new control trains the same Compact architecture from its initial seed and accumulates all 512 reply gradients before clipping and updating its weights.

Both schedules use the same input order, 64 sampled starts per reply where available, seven prediction positions, prefix objective and AdamW settings. The learning rate for control update $j$ equals the original rate at update $64j$. The first control update therefore uses 0.0004, the peak rate. The last uses 0.00004. The comparison measures the combined effect of gradient averaging, clipping frequency, optimizer state updates and sampling the rate curve at these endpoints. A result within Compact leaves the causes of poor predictions in other architectures open.

| Replies processed | Original update | Control update |
| ---: | ---: | ---: |
| 18,432 | 2,304 | 36 |
| 36,864 | 4,608 | 72 |

CPU job 14456254 reconstructed the input stream, the per-reply draws and the original update records. They cover 57,695,503 input tokens, 2,334,477 prediction starts and 16,211,186 valid labels. For each original update, the checker compared the input count, first and second position counts, total labels and learning rate. The draw positions come from replaying the seeded sampler. The original logs record counts for each update.

1. Use the [source staging procedure](#run-and-verify) with the full commit IDs below. Set `work` to the private study directory and `match` to the completed two-pass run. Create the private log directory before submission.

```bash
umask 077
mkdir -p "$work/logs"
prepare=2b42a7acb501e8eaca7d81a518340d924deaff6f
trainer=ef61021fbf927d7d42a912fd4ffdc08bcb6e0716
cd "$work/source/$prepare"
sbatch --output="$work/logs/%x-%j.log" training/reuse/update_inputs.sbatch "$match" "$work/update-schedule"
```

2. After the input check succeeds, set `check_job` to its Slurm ID. From the trainer directory, use the same input receipt for both cards. The commands reproduce the hardware requests from jobs 14456272 and 14456273. Node `ins048` provides the H100 PCIe used for the reference hardware comparison.

```bash
cd "$work/source/$trainer"
plan="$work/update-schedule/$prepare/${check_job}-0/inputs.json"
args=(training/reuse/update_control.sbatch "$plan" "$work/update-control")
sbatch --constraint=A6000 --output="$work/logs/%x-%j.log" "${args[@]}"
sbatch --constraint=h100 --gres=gpu:h100:1 --nodelist=ins048 --time=03:20:00 \
    --output="$work/logs/%x-%j.log" "${args[@]}"
```

3. For each run, verify the checksums in `trained.json` for `fixed-0036.pt` and `fixed-0072.pt`. Compare the two fixed visits with their matching original checkpoints. Keep the second pass as the primary contrast even if the validation score peaked earlier. Report the physical training cards and elapsed training time separately from inference. Compare the checkpoints in the same inference process and retain the paired request times, complete answers and verification counts.

The trainer checks the fingerprint of the reconstructed groups. Each update must match the expected label counts and learning rate. When Slurm sends a time warning, the trainer saves the last completed step and requests another allocation. It restarts the interrupted group from its first reply.

4. To compare both training schedules, stage commit `0296a54e7d405bbeaddb52fc25bcb1f18e336a22` and set `job` to the training allocation ID. Use the same math panel as P1. The reader reconstructs each of the 72 groups and the progress at each restart. It checks the learning rates, validation records and hashes of both fixed checkpoints.

```bash
bench=0296a54e7d405bbeaddb52fc25bcb1f18e336a22
cd "$work/source/$bench"
control="$work/update-control/$trainer/$job"
args=(training/reuse/verified.sbatch updates "$panel" "$work" "$match" both "$control")
sbatch --output="$work/logs/%x-%j.log" --constraint=A6000 "${args[@]}"
```

For the H100 replication, use the H100 control directory and request `--constraint=h100 --gres=gpu:h100:1 --nodelist=ins048`. Each inference process compares serial Qwen with four checkpoint pairs of chain and tree runs. Each pair uses a seven-position chain and a 31-node tree with the same seven positions. The primary comparison uses the chain at updates 72 and 4,608. The first pass tests when any difference emerges. The tree comparison tests whether branching changes the effect.

The development run compares an A6000-trained control with the original H100-trained Compact. Both checkpoints run on one physical GPU for timing. A difference can reflect training hardware as well as the update schedule. The H100 PCIe replication holds the training GPU model fixed. Each `requests.json` records the training GPU models and both training receipt hashes. The timing record identifies the physical inference GPU.

## Train Compact to reduce the remaining Qwen calls

A correct extra token changes the point at which the next proposal starts. That change can skip a long, easy continuation. The experiment tests whether the expected cost of the remaining reply helps a drafter choose which errors to correct during training. The deployed model keeps the same architecture, seven prediction positions, recursive shortlist of 16 tokens and 31-node tree.

### Training signal

Let $i$ index the current token in a frozen Qwen reply. Compact and the verifier advance by $a_i$ tokens, including Qwen's correction. Let $j=i+a_i$. When a proposed path misses the next token, one additional correct edge can move the next start from $j$ to $j+1$. A miss can occur when the shortlist omits a token or when the tree omits an available branch. Exclude the last correction and any position that already reaches the model's full depth.

Consider a controlled change that recovers one extra token with independent probability $p_i$. Set $p_i=0.25$ at every eligible miss and zero elsewhere. The value 0.25 specifies a sensitivity experiment. The actual trained model can make larger changes, introduce errors and alter many predictions at once.

Count one unit of work per Qwen call. The expected number of remaining calls follows the recurrence below, with zero work at the end of the reply.

$$V(i)=1+(1-p_i)V(j)+p_i V(j+1).$$

Use only the first successor at ineligible positions. Start at the first generated token with reach probability $q_0=1$. Each position sends $q_i(1-p_i)$ to the original successor and $q_i p_i$ to the following position when eligible. The negative derivative below gives the expected saving per unit increase in the recovery probability at one eligible position.

$$-\frac{\partial V(0)}{\partial p_i}=q_i [V(j)-V(j+1)].$$

The expression can be negative. The training rule uses the positive part so the optimizer always learns to predict a correct token. A zero weight removes only the extra emphasis on a missed edge. The ordinary token loss still trains that position.

### Comparison fixed before training

Start four copies of the FP32 Compact weights from update 4,608. Each copy has its own fresh AdamW optimizer. Set the learning rate to 0.00004, weight decay to 0.01 and moment coefficients to 0.9 and 0.95. Clip the gradient norm at one. Each model receives the same 512 replies in seed 42 order, eight at a time. Keep the weights after exactly 64 updates. All 63,309 eligible starts receive supervision. Qwen supplies the first generated token and its stored answer supplies the hard labels. The training loss assigns a coefficient of 0.75 to the Kullback-Leibler divergence from Qwen to Compact. The negative log probability of the stored token and the cosine distance from Qwen's hidden state each receive a coefficient of 0.25.

| Method | How the training loss distributes weight within each reply |
| --- | --- |
| Prefix | The original early-position rule assigns all weight. |
| Immediate | The prefix rule assigns half. The first missed positions share the other half in proportion to their reach probabilities. |
| Future | The prefix rule assigns half. The first missed positions share the other half in proportion to their positive expected savings. |
| Rotated | The future weights rotate by half a group within each reply, prediction position and type of miss among reachable positions. |

If a reply has no positive saving, all four methods use the prefix rule. The prefix component stays fixed. The rotation preserves the distribution of the extra weights within each group. It changes which start receives each weight, including the correspondence with its reach probability. The immediate rule controls for reach. Each reply contributes one unit of total weight.

**Primary comparison.** On the 128 separate development replies, compare the total number of Qwen calls for future and immediate weighting with a 31-node tree. Replay the original and trained models on the same device. Follow each model's own sequence of starts. Estimate uncertainty by resampling whole replies in pairs. The 128 replies have informed earlier experiments, so an independent test is necessary for a publication claim.

**Interpretation.** Report the unchanged checkpoint, the prefix continuation and the rotated control alongside the primary comparison. Check a 15-node tree and the seven-position chain separately. A reduction in calls supports further timing work. A speed or cost claim requires identical inputs, matched GPU measurements, output checks and a separate account of the additional training work. The sensitivity calculation uses the recorded answers only during training and offline analysis.

### Verify the sources and run a CPU pilot

1. In the private verification directory, stage each registered revision under `source` with its full commit hash as the directory name. Include `training`, `tests` and `tools` in the archive. Generate `release.sha256` over the extracted contents. Set `private` to the verification directory and `match` to the original Compact run containing `trained.json` and `fixed-4608.pt`.

2. In the first source directory, reconstruct the training labels. The program checks the eight capture receipts, eight grid receipts and all 512 training replies. It checks the split metadata and skips the validation tensors. The private schedule contains only training records.

```bash
states="$private/greedy/cca46cebe54b5748b71cad52b0ba65ab2b4d0ae9"
grids="$private/grids/3c24f5edb87e320ceff642f80f758a6807a2d427/matched-4608"
log="$private/logs/%x-%j.log"
cd "$private/source/e9358096cd8c25c4ad8deade892ebb0851d24d41"
sbatch --parsable --output="$log" training/reuse/recovery_source.sbatch \
    "$states" "$grids" "$private/recovery-source"
```

3. Run the independent one-update pilot. The pilot uses the first training reply from each shard. It verifies that all four optimizers receive gradients and produce distinct finite weights. The pilot discards those weights.

```bash
cd "$private/source/0924fab9a5598f845f8757f3ea31941b8ea0978e"
sbatch --parsable --output="$log" training/reuse/recovery_pilot.sbatch \
    "$states" "$grids" "$match"
```

### Run the four continuations on the same inputs

The CPU pilot in job `14457314` verified 68,254,720 trainable parameters. Every model changed after the update. The recomputed Qwen prediction matched all 1,016 stored labels in the pilot. The training schedule from job `14457307` agrees at all 63,309 starts with both the advance and the type of miss from analysis job `14457260`. Both reconstructions use the same tree reference.

1. Stage the cache and training releases as above. Set `project` to a private scratch directory and keep the original `states`, `match` and `log` variables. Build separate archives for training and validation. Each file inside an archive must match its original capture checksum.

```bash
cache_rev=0a25d5890f6818bd92782501827b641f8aaefe3f
cd "$private/source/$cache_rev"
sbatch --parsable --output="$log" training/reuse/recovery_cache.sbatch "$states" "$project/cache"
```

2. After checking both archives, set `cache_job` to the successful job number. Job `14457366` prepared the original pair. The registered schedule has SHA-256 `49cc4720f364ea043187f9af3b1243ce7f0b8b1f5c567be020e81bfd3c75c493`. The training script checks the schedule, original inputs, weight files and membership before the first update.

```bash
schedule="$private/recovery-source/e9358096cd8c25c4ad8deade892ebb0851d24d41/14457307-0/schedule.json"
archives="$project/cache/$cache_rev/$cache_job-0"
cd "$private/source/2e70921ee02b6e47c1801e340945f39fb645c00e"
fit=training/reuse/recovery_train.sbatch
inputs=("$states" "$match" "$schedule" "$archives" "$project/fit")
sbatch --parsable --output="$log" --time=06:30:00 --cpus-per-task=16 --mem=64G \
    --constraint='mem512|mem1024' "$fit" cpu "${inputs[@]}"
sbatch --parsable --output="$log" --time=01:40:00 --constraint='A6000|l40|l40s' \
    --gres=gpu:1 "$fit" dev "${inputs[@]}"
sbatch --parsable --output="$log" --time=01:40:00 --constraint=h100 \
    --gres=gpu:h100:1 "$fit" h100 "${inputs[@]}"
```

3. In the run directory, inspect `concentration.json` for the largest weight and effective number of weighted labels per reply. The latter equals the inverse sum of squared weights. The records in `complete.json` give the gradient norm and clipping factor at every step. Steps 1, 32 and 64 also record cosine similarities for every model pair. These values show how closely the gradients align and how closely the resulting parameter changes align.

4. If a run pauses before completion, check `resume.json` against `resume.pt`. Append the previous run directory as the final argument to the matching command. Use the same release and device type. The trainer restores all four optimizers and continues in a new directory.

5. After training, check `development.json` against the completed training receipt. The evaluator reopens the four fixed checkpoints. It compares each model with the frozen parent on all 128 development replies. GPU runs compare every 31-node tree with the reference and check the first and last proposals on each reply against direct execution. These outputs measure verification calls along recorded Qwen replies. The physical training time includes shared operations and diagnostics across the four models. Report that time separately from generation.

The original CPU, development GPU and H100 jobs are `14457411`, `14457412` and `14457413`. The original CPU pilot, cache and training runs use node `ins042`. The archive and training checks preserve the original byte contents even when the cluster assigns a different node.

### Check how each training objective changes the work

1. After a training run finishes, set `run` to its output directory. The example uses the first CPU job. Use the matching device and job directory for each subsequent run. Stage the analysis release under the private source directory.

```bash
run="$project/fit/2e70921ee02b6e47c1801e340945f39fb645c00e/cpu-14457411-0"
paths="$private/recovery-value/f563b797514a99954c2429aeea669297e5a85742/compact-14457260-0/trajectories.csv"
cd "$private/source/64377ba7dd22ab0e4d4faa545cb7996913ab5421"
sbatch --parsable --output="$log" training/reuse/recovery_export.sbatch \
    "$run" "$states" "$schedule" "$paths" "$private/recovery-results"
```

2. Check `reference.csv` for agreement with the independent CPU replay of the original checkpoint at 15,495 starts. The 15-node and 31-node trees originally required 5,820 and 5,471 calls respectively. The exporter rejects a changed advance on the CPU. For each GPU run it reports any differences. Compare all five models on the same device.

3. Read the row labeled `primary=1` in `comparisons.csv` first. A positive saving means that future weighting takes fewer Qwen calls than immediate weighting. The interval uses 10,000 paired samples of whole replies with replacement within each source. The two `omit` columns give the range when dropping one reply at a time. The remaining comparisons show how the result changes with the control or the search method.

4. Use `changes.csv` to trace the difference. At each start reached by the new model, measure the remaining calls under the control after each model's advance. Subtract the count after the new advance from the count after the control advance. The sum over the new model's path equals the total calls saved. The exporter checks this identity. A longer advance can increase the remaining calls when it skips a position where the control would have made more progress.

5. Check `levels.csv` for the number of capped replies and `concentration.csv` and `directions.csv` for optimizer behavior. The training comparison measures verification work on fixed replies. A separate generation experiment must measure speed and answer quality.

### Compare Golem and SGLang with a queue of 24 requests

**Each method receives all 24 GSM8K development questions in one wave.** The first pass submits questions 8 through 31 in order. The second pass reverses both the question order and the method order. The 192 held-out requests stay sealed.

The controlled decoder fills four slots and assigns the next waiting prompt to each slot that becomes free. Serial Qwen generates one token per active request at each verification step. Both Golem methods check 31 DSpine candidates plus the current token per active request. The original Golem runs a separate draft for each request. The grouped version combines the active drafts while each request keeps its own cache.

SGLang receives one batch of 24 requests with `max_running_requests=4` and prefix caching disabled. Native DSpine proposes 15 tokens per verification. The launcher starts a fresh process for each SGLang method and pass. The program checks request IDs and output order when the batch returns. SGLang controls admission and scheduling internally, so only the controlled runs establish first-in, first-out admission.

Before each process loads its model, the launcher checks the request plan against the digest from registration. Each method warms up with a separate 24-request wave that rotates four prompts and limits each response to 64 tokens. The controlled warmup must exercise all four slots and refill a slot. The reported times exclude startup, warmups and replay. The controlled timer starts with prompt tensors on the GPU. The SGLang timer starts with token IDs on the host and includes the engine call.

1. Reuse the private directory, training root, screened panel and qualified SGLang wheel directory from the previous Golem comparison. From the verified checkout, submit one development GPU job.

```bash
cd "$private/source/$REUSE_COMMIT"
export HPML_TRAIN_ROOT="$root" HPML_VERIFIED_ROOT="$private"
mkdir -p "$private/logs"
sbatch --parsable --job-name=hpml-golem-queue --partition=short --qos=free \
  --constraint='A6000|l40|l40s' --gres=gpu:1 --cpus-per-task=13 --mem=80G \
  --output="$private/logs/%x-%j.log" training/reuse/native.sbatch \
  --golem-queue --mirrored dspine-depth 24 "$panel" "$kernel"
```

2. After the job finishes, set `result` to the matching `golem-queue-24-*` directory under `$private/runs/$REUSE_COMMIT`. Set `gpu` to the recorded label, which can be `A6000`, `L40` or `L40S`. From the same checkout, verify the run against the persistent model files.

```bash
"$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.golem_queue verify \
  --root "$root" --study "$panel" --gpu "$gpu" --out "$result"
```

3. In `totals.csv`, read phases `0` and `1` separately before checking `pooled`. Each wave clock starts after warmup and includes prompt processing, waiting and generation through the final response. The program counts each wave once when it divides generated tokens by elapsed seconds for `tokens_s`. For `gpu_s_correct`, it divides those seconds by the number of correct answers, including time spent on errors and responses that reach the 2,048-token cap. The field stays blank when every answer misses.
4. Check `mismatch_target` against each runtime's own Qwen, `mismatch_controlled` against controlled Qwen and `mismatch_repeat` across orders. The controlled replay checks each generated token against a separate single-request Qwen run. It also reconstructs slot assignments, tree decisions and stopping points from the untimed traces. A discrepancy invalidates the run. Native differences remain visible in the scores.
5. In `comparisons.csv`, read `elapsed_ratio` as the time for `before` divided by the time for `after`. A positive `correct_cost_saved_pct` means that `after` used fewer GPU seconds per correct answer. When `exact` is false, inspect the output differences before attributing a speed change to the implementation. Grouped BF16 projections can change the draft tree even when every output token agrees. Compare `calls` and `accepted` for the two Golem methods to see whether their verification work changed.
6. For the controlled methods, check how often the queue fills all four slots. The `slot_utilization` column averages the fraction of occupied slots over verification calls. The `slot_time_utilization` column weights each call by its decode time, excluding prompt processing. The `tail_fraction` column counts the share of calls with fewer than four active requests. The SGLang rows leave these fields blank because the batch response omits the active set for each call.
7. In the controlled rows, compare `mean_wait_s`, `mean_first_s` and `mean_ready_s`. Each clock starts when the full wave arrives. The clocks end when the decoder admits a prompt, observes its first token or finishes its response, respectively.

The two passes repeat one workload on one physical GPU. The pooled totals describe 48 answers to 24 distinct questions. The study reports descriptive comparisons without confidence intervals because the questions share one wave clock.
