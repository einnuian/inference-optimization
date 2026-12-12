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
