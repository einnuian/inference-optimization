# Qwen3-8B development measurements

Each A6000 file contains timing and verification counts for one GPU allocation. The rows preserve prompt pairing within the file. The export omits prompt text, token IDs and device identifiers.

| File | Experiment | Commit | Timing records | SHA-256 of the full timing file on the cluster |
| --- | --- | --- | ---: | --- |
| [a6000-14370654.csv](a6000-14370654.csv) | Same-card pilot | `6905069` | 240 | `30749ff7db4ce0a2a43bfd3444e8606b3423ac9bfa400cfd746cb9a2e883869a` |
| [a6000-14370714.csv](a6000-14370714.csv) | New compact model at update 256, uniform weighting | `adcd651` | 80 | `11bbaf5738312b4e755adcbf6a1aed7976de838fca71715967392936bdbaf589` |
| [a6000-14370945.csv](a6000-14370945.csv) | Fixed-order Qwen | `8717816` | 200 | `8d030dff11b2c8cb56a0675aba05d2fc14f7f2829f1e170906206be25ba7acdd` |
| [a6000-14371104.csv](a6000-14371104.csv) | Draft length and attention pattern | `7104f29` | 440 | `076c65214e953397cb668647a5c0e072f7af44cd18ad24e01d5138de89a0751f` |
| [a6000-14371301.csv](a6000-14371301.csv) | Compact model with early-token weighting at update 2,304 | `adcd651` | 80 | `a02e8f5b8de0d98eacaaa9c49e861e58e639e63ed3da77b85ad1c2df5c6f575b` |
| [a6000-14371861.csv](a6000-14371861.csv) | First branching comparison with DSpine and xPress | `d5eaffe` | 360 | `d20c07fe6ad4d65cabe86cda14a47df4b15b26b7b6ae3c5392da48296c6915e3` |
| [a6000-14371726.csv](a6000-14371726.csv) | Released models on all 30 prompts before the normalization fix | `0fb2255` | 1020 | `0b83317e5e7e40c9cb551dd38439e79f6e7beb3288185a64fcfa1e9935228504` |
| [a6000-14371935.csv](a6000-14371935.csv) | Compact continuation with 1,407 matched substitutions, selected update 2,048 | `c4b6dda` | 80 | `b3c688d30dd441d27e1fdceceadc85ea361d04a879e4e1f80b5f7737c34af06f` |
| [a6000-14372201.csv](a6000-14372201.csv) | Fixed normalization and recorded chain graphs. Exclude tree timings. | `a9f9d8b` | 420 | `a407d8e379d8b6791780df55732e9ad617e5d2f9926dbddb3b6cd79d0a5bfe6c` |
| [a6000-14372475.csv](a6000-14372475.csv) | Our drafter and released drafters on the same card | `c4b5483` | 400 | `2979a04d643124cecd2397745e7305a3570797adc165ccd43f574af86598e927` |
| [a6000-14373871.csv](a6000-14373871.csv) | Branching with DSpark and DSpine on 30 prompts | `347a837` | 1740 | `1986ab81f18e39a47c941691317a6da641898ec9541df2ee698c812cee57a8a5` |

## What Compact saved on an L40

A seven-position Compact drafter generated 3,132 tokens in 42.05 GPU seconds with one chain and 36.10 seconds with a 15-node tree. The tree reduced elapsed time by 14.15% and improved 29 of 30 requests. A paired 95% interval ranges from 12.35% to 16.19%. We resampled prompts within each of ten sources 10,000 times. The interval describes variation across the development prompts. It excludes variation across devices and allocations.

| Method | Qwen checks | Tokens per second | GPU seconds per 1,000 tokens |
| --- | ---: | ---: | ---: |
| Serial Qwen3-8B | 3,102 | 41.06 | 24.36 |
| Local DSpark, fresh | 3,056 | 31.82 | 31.43 |
| Local DFlash, fresh | 3,014 | 33.11 | 30.20 |
| Compact, fresh | 1,488 | 73.10 | 13.68 |
| Compact, seven-position chain | 1,488 | 74.49 | 13.43 |
| Compact, 15-node recursive tree | 1,241 | 86.76 | 11.53 |
| Released DSpark, 15-node recursive tree | 597 | 151.34 | 6.61 |
| Released xPress, 512 candidates | 562 | 162.80 | 6.14 |
| Released DSpine, 15-position chain | 568 | 161.89 | 6.18 |
| DSpine, search over two alternative branches per position | 515 | 175.78 | 5.69 |

The fresh implementations regenerate draft tokens from the confirmed prefix at each round. Each local model uses that same interface. The two timed Compact graph methods use the same trained weights and seven prediction positions. Searching alternatives removed 247 checks. The tree took 29.09 milliseconds per check including its share of prompt processing. The chain took 28.26. The additional work per check consumed part of the benefit. Our tree with released DSpine weights still generated just over twice as many tokens per second as the Compact tree.

All listed methods matched the serial implementation on every output token. Across the [22 methods](l40-pilot-14454610.csv), the Transformers reference matched the serial implementation on 22 prompts. A separate Qwen graph matched on 19. The [paired timing comparisons](l40-contrasts-14454610.csv) require equal output tokens. Nineteen serial answers reached 128 tokens. These timings describe short generation on mixed prompts. Assessing answer quality requires complete answers and separate grading.

Job 14454610 ran on one NVIDIA L40 with release `81b3732`. Slurm stopped the allocation after 900 measurements. We retained the complete first pass of 660 measurements. Ten prompts, one per source, also completed the [reverse order](l40-reverse-14454610.csv). The Compact tree saved 16.81% of chain time in both orders on those ten prompts. The remaining 20 measurements form an incomplete request.

The [pilot scorer](../../../training/reuse/pilot_partial.py) checks Slurm's recorded command, the frozen model loader and the selected checkpoint against the 4,608-update digest. The loader checks the weights before use. The time limit prevented the normal final receipt. Job 14456525 reproduced each first-pass table from job 14456478. The SHA-256 of the timing records is `ab01b78ed441d1a07245bfa658867eec67b2de2768c461fae1b04f49f22ececf`.

## What the locally trained models learned

The second training pass reduced Compact's Qwen checks from 2,838 to 2,499 on 24 complete math answers. All 24 questions improved. The reduction was 11.95%, with a paired 95% interval of 10.21% to 13.68%. Training with up to 512 starts per reply in a single pass produced a similar result. Compared with the two-pass checkpoint, the denser model saved 30 checks, or 1.20%. The interval spans a 0.08% increase to a 2.63% reduction. The two models still need a paired GPU comparison.

| Seven-position chain | Qwen checks | Checks with two or more matches | Checks with seven matches |
| --- | ---: | ---: | ---: |
| Local DSpark | 7,347 | 0 | 0 |
| Local DFlash | 7,131 | 1 | 0 |
| Compact after 2,304 updates | 2,838 | 1,158 | 108 |
| Compact after 4,608 updates | 2,499 | 1,199 | 150 |
| Compact with 512 starts | 2,469 | 1,219 | 157 |
| Compact with retrieval and 64 starts | 2,541 | 1,240 | 123 |

Each model starts at the first generated token. At each check it proposes up to seven further tokens from the confirmed history. The replay advances by the number of consecutive matches and one correction or bonus token, stopping at the end of the answer. Models therefore visit different positions. The [per-question records](chains-14455953.csv) retain both these paths and a common grid sampled every 16 positions. The [totals](chain-totals-14455953.csv) count 7,581 answer tokens. Qwen on the CPU preferred a different next token at 26 positions. We preserved the answers from A6000 job 14404329 throughout. The [comparisons](chain-pairs-14455953.csv) use 10,000 paired resamples of whole questions within the four length groups. These counts estimate verification work on a fixed answer.

### How much the preceding context contributes

Local DSpark generated one distinct seven-token block across 484 shared positions. Local DFlash generated 21, including one block on 379 occasions. Compact at 4,608 updates generated 468 distinct blocks. A diverse block can still be wrong, so we also measured how well a proposed block fits its original context.

For 370 positions with seven available labels, another question contained the same last confirmed token. We [substituted drafts](chain-context-14456127.csv) from those questions, giving each donor question equal weight. Compact at 4,608 updates averaged 3.10 consecutive matches with its own proposal and 0.67 with the substitute. Local DFlash averaged 0.078 and 0.072. Local DSpark averaged 0.016 in both cases. These positions share questions and histories. They measure sensitivity to context within the 24 answers.

### What the authors' implementation reproduces

We checked the first four answers with both our implementation and the authors' DeepSpec model code. Across [98 shared positions](chain-control-14456128.csv), local DSpark matched two tokens in both implementations. Released DSpark matched 591 in each. Local DFlash matched ten in each, while released DFlash matched 560 and 561. The [independent routes](chain-native-14455987.csv) took 1,493 checks with local DSpark and 221 with released DSpark in both implementations. Local DFlash took 1,434 and 1,435. The [second reconstruction](chain-replication-14456128.csv) checks the shared inputs.

The local checkpoint problem persists with the authors' implementation. This finding limits the architecture claim. Matching 36,864 reply presentations leaves a large difference in training dynamics. Compact received 4,608 updates and each local reference received 72. The controlled training experiment changes update frequency within Compact while preserving the sampled starts.

## How proposal depth and branching affect Qwen calls

Longer proposals account for most of the reduction in verification work on 24 development questions from GSM8K. Branching saves additional calls at every depth. Qwen supplies the first token of each answer. We replay the remaining 7,557 tokens of the 7,581 recorded tokens. Each policy starts its next proposal at the position it reaches, so a change in one round can alter the rest of the answer. The [depth comparisons](depth-effects-14455883.csv) hold the DSpine transition scores fixed and restrict the positions that search can use. Each tree has room for 31 candidate tokens. A chain follows the highest scoring token at each position.

| Proposal | 7 positions | 15 positions | 23 positions | 31 positions |
| --- | ---: | ---: | ---: | ---: |
| Greedy chain | 1,071 | 649 | 529 | 501 |
| Tree with four parents per level | 981 | 569 | 471 | 454 |
| Tree with global path ranking | 981 | 569 | 471 | 454 |

Extending the chain from 15 to 31 positions saves 148 calls. Adding branches at depth 31 saves another 47 calls, or 9.38% of the remaining 501. Fifteen answers improve, eight tie and one takes more calls. The 95% paired bootstrap interval spans 5.50% to 12.48%. We draw whole questions within each question length quartile. The two trees make the same progress at every visited position at depth 31. A timing comparison can therefore test whether either search uses less GPU time for the same work.

Individual changes save 68 calls and add 21, for a net saving of 47. At each position that the tree visits, we compare the chain’s remaining calls with one tree round followed by the chain. Summing these changes gives the exact difference in final calls. A longer accepted prefix can lead to a position where Qwen rejects the next proposal early. Assume both methods process the prompt in the same time. The tree breaks even when each round costs 10.35% more on average than a 31-position chain round.

### How the GPU timing compares with the replay

The [A6000 records and CPU replay](ranking-full-14456357.csv) preserve the answer for each policy. Job 14404329 computes 31 positions in both GPU conditions. Allowing search to use positions 16 through 31 lowers verification calls from 569 to 458 per pass. The total time for both passes falls from 38.169 to 31.113 seconds. The two passes produce 15,162 tokens, or 487.32 tokens per second at depth 31. The GPU and CPU use different numerical paths. The CPU counts 454 calls at depth 31, so we use the GPU counts to interpret its timing.

Dividing the transition scores by two before normalization spreads probability across more alternatives. At depth 31 this change raises CPU calls from 454 to 481 and GPU calls from 458 to 485. GPU time rises to 32.879 seconds. The [first 128 tokens](ranking-first-14456357.csv) show the same direction. The [paired estimates](ranking-horizon-14456357.csv) give a 7.43% increase in calls on short prefixes and a 5.95% increase on complete answers. The [difference](ranking-changes-14456357.csv) has a 95% interval that includes zero. We retain the original scores for the main comparison.

### Can a learned rule choose better branches?

In each of four folds, we use 18 questions to choose a ranking and fit a rule that exchanges a leaf for another candidate. We evaluate on six questions in the remaining length quartile. The [policy results](ranking-edits-14455802.csv) show that the rule predicting later calls ties the selected fixed DSpine ranking at 455 calls. A rule that predicts immediate progress takes 452. Shuffling the future cost labels within each depth gives 450. Compact saves two calls out of 1,886 with the predictor of later calls. Its 95% interval spans a 0.16% increase to a 0.41% reduction. Neither result supports deploying the predictor.

The [hindsight calculations](ranking-limits-14455802.csv) explain the opportunity. With the original ranking and the correct continuation available at each decision, choosing the edit that advances furthest takes 433 DSpine calls. Choosing edits to minimize all remaining calls takes 419. Those figures use future information. A useful runtime rule has to recover enough of this gap from the current prefix to cover its own time.

A separate experiment chooses the ranking on 512 short training replies and evaluates on 128 development replies. The [short reply comparison](ranking-short-14455803.csv) favors a ranking that reduces a path’s score more when a transition is uncertain. The original tree takes 5,471 calls and the selected tree takes 5,433. Predicting future cost raises that count to 5,434. Predicting immediate progress takes 5,432. The difference is too small to support a GPU implementation. We reuse these development replies for diagnostics. The final independent comparison remains separate.

### How much could longer Compact proposals save?

The [Compact extension calculation](compact-depth-14455883.csv) preserves the first seven predictions at each position. After all seven match, we allow up to eight additional correct predictions at zero cost. The [per-question results](compact-depth-cases-14455883.csv) give 1,895 tree calls with seven positions and 1,611 with the longest possible extension. An oracle that chooses the extension length at each step takes 1,501 calls. The oracle can save 20.79% under these assumptions. On [128 short replies sampled from the training split](compact-depth-short-14456233.csv), the same calculation saves at most 3.74%. On the [128 short development replies](compact-depth-validation-14455884.csv), the oracle reduces 5,471 calls to 5,261, a 3.84% saving. Capping the same 24 math answers at 128 tokens still allows an 18.99% reduction. Answer length alone therefore fails to explain the gap. The bounds assume fixed early predictions and free additional positions. Training a longer drafter can change early predictions, and the GPU incurs the cost of computing the extra positions. We therefore evaluate the first seven positions and all 15 positions from the same trained checkpoint.

## What the following position tells us about a candidate

Compact can assign a slightly better probability to a token by looking at what the model predicts would come next. The change saves one Qwen call across 128 short development replies. A simpler rule that discounts uncertain transitions uses 18 fewer calls than this new predictor. The evidence supports a small improvement in probability estimation. The timing experiment should prioritize methods that can save more verification work.

Compact produces 16 possible tokens per position. For each candidate, we measure the probability of its most likely successor and how closely its successor distribution resembles the average across candidates. The fitted score also accounts for the current token probability, rank, position and membership in the greedy path. The final position has no successor, so we set both additional features to zero.

The [first fit](successor-effects-14456435.csv) uses 512 training replies. The [control study](successor-controls-14456618.csv) reuses that split and checks what happens when each candidate receives another candidate’s successor features. Both jobs produce identical common fields for all [128 development replies](successor-replies-14456618.csv). The 57,561 observations include all reachable positions through the first missing token. Of these, 43,821 include Qwen’s token among the candidates. We evaluate conditional log loss on those observations. The call count includes misses and follows each policy’s own continuation.

| Scoring rule | Correct first choices among 43,821 | Qwen calls |
| --- | ---: | ---: |
| Current features with probability and rank | 28,382 | 5,452 |
| Same inputs plus the candidate’s own successor | 28,395 | 5,451 |
| Successor features moved one place | 28,371 | 5,451 |
| Successor features moved five places | 28,385 | 5,451 |
| Successor features moved eight places | 28,385 | 5,454 |
| Successor features moved 13 places | 28,380 | 5,450 |

Using the candidate’s own successor reduces average log loss by 0.00161 nats relative to the first row. The paired 95% interval spans 0.00097 to 0.00224 nats. We resample whole replies within the seven prompt sources. The corresponding reduction in Qwen calls is 0.018%, with an interval from a 0.198% increase to a 0.234% reduction. Better probabilities can leave the selected tree unchanged. Even when a tree changes, the difference must occur on a verified path and reduce future work to help latency.

## How admitting the next request changes the work

Keeping four slots busy saves more group calls in this replay than widening the last tree. With 24 math questions available at the start, immediate refill reduces group checks by 37.37% for DSpine and 32.90% for Compact. At a fixed width of 32 the schedules process the same Qwen rows and follow the same path for each request. Fuller groups can take longer per call. The GPU experiment measures the difference in elapsed time.

Each round combines all active requests into one Qwen call. One request uses 32 rows to check the current token and 31 candidate nodes. A group waits at a barrier until all four requests finish. The next group then starts. With immediate refill, each free slot takes the next question in the original order.

| Policy on the 24 full answers | DSpine group calls | Compact group calls |
| --- | ---: | ---: |
| Six groups with a barrier, 32 rows | 198 | 772 |
| Six groups with a barrier, 48 rows for the final request | 193 | 764 |
| Immediate refill, 32 rows | 124 | 518 |
| Immediate refill, 48 rows for the final request | 124 | 517 |
| Immediate refill, 64 rows for the final two requests | 123 | 513 |

At width 32, DSpine reduces the sum of completion times across the 24 requests from 2,882 to 1,634 rounds. Compact reduces the sum from 11,211 to 6,750 rounds. Both schedules measure each wait from a common arrival at round zero. These counts give equal weight to each round and exclude prompt processing. The result holds in direction across 12 rotations and reversals of the same questions. The rotations test sensitivity to order.

### When wider trees pay for their cost

In the six separate groups, DSpine runs 93 rounds with one request. Increasing the width for that request from 32 to 48 reduces these rounds to 88. The GPU can spend up to 5.68% longer per solo round before losing the gain, assuming the other work takes the same time. With immediate refill only eight solo rounds remain. Both widths take eight rounds and the wider policy adds 128 rows. The [arrival replay](arrivals-math-14457199.csv) covers 13 policies. The 1,248 records reproduce the output of job 14457172 byte for byte.

On 128 short development replies, Compact uses 1,806 group calls at width 32. Widening to 64 for the final two requests saves 33 calls, or 1.83%, with a paired 95% interval of 1.08% to 2.66%. The total number of verification rows increases from 175,072 to 197,248. Average time per group call can increase by 1.86% before the change loses its advantage. Width 16 processes 46.81% fewer rows than width 32 and needs 1,904 calls. It saves decode time if each call costs over 5.15% less on average. These comparisons support measuring several fixed widths on the same card.

The uniform-width results cover [complete and truncated math answers](quartets-math-14457102.csv) and [short development replies](quartets-short-14457103.csv). The separate simulations for [math](quartets-flex-math-14456941.csv) and [short replies](quartets-flex-short-14456942.csv) allow different widths within a group in increments of eight. Directing more rows to requests with slower past progress changes 1,806 group calls to 1,796 on the short replies. The same rule changes DSpine's 198 calls to 202 on complete math answers. The GPU implementation uses uniform widths within each round.

The [replay procedure](../../../training/reuse/README.md#compare-tree-widths-with-four-concurrent-requests) describes the input checks. Revisions `054c64a`, `7402ac0` and `0864420` produced the flexible, uniform and arrival tables respectively. The intervals use 10,000 paired draws of four-request groups with seed 20261213. The CPU tables hold the recorded answers fixed. The following command checks the five files and independently reconstructs all 288 fixed-width schedules with one common arrival time.

```bash
python3 -B -m training.reuse.refill_effect measurements/results/qwen3-draft-reuse
```

## Where one extra token reduces Qwen calls

Recovering one missed prediction has more potential to help Compact on these replies. For DSpine, most of the potential lies in branches that survive the shortlist and then lose a place in the tree. The two drafters therefore call for different experiments.

### Where each proposal ends

The math replay holds the recorded answer fixed at the 26 positions where a separate CPU projection of Qwen chose a different token. Each row uses a 31-node tree and follows the model's own sequence of starts on frozen answers. At the first missing edge, the correct token can be absent from the 16 candidates at that position or available and omitted from the tree. The remaining calls reach the model's maximum depth or end the reply. Compact can propose seven positions and the extended DSpine can propose 31.

| Model and development set | Qwen calls | Absent from list | Omitted from tree | Full depth | End of reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSpine, 24 complete math answers | 454 | 83 | 325 | 22 | 24 |
| Compact, same 24 answers | 1,895 | 949 | 719 | 203 | 24 |
| Compact, 128 other replies capped at 128 tokens | 5,471 | 3,563 | 1,683 | 97 | 128 |

Suppose a correction lets the model advance by one extra token. The next call starts at a different prefix. If the original next call would have accepted a long proposal, the change can increase the number of calls still needed. The [math counts](recovery-totals-14457259.csv) and [128-token counts](recovery-totals-14457260.csv) measure that effect separately at every eligible miss. Each intervention changes one advance and resumes the original rule at the resulting prefix.

| Model and set | Eligible misses | Fewer calls | Same calls | More calls |
| --- | ---: | ---: | ---: | ---: |
| DSpine, math | 408 | 50 | 338 | 20 |
| Compact, math | 1,668 | 625 | 999 | 44 |
| Compact, 128 other replies | 5,246 | 2,197 | 2,942 | 107 |

### How much a one-token intervention could save

The second calculation allows repeated corrections. At each eligible miss it recovers exactly one extra token with probability 0.25. The next start depends on that choice. The calculation averages over all possible paths. The assumed probability defines a sensitivity test. The replay uses knowledge of Qwen's answer, so a deployed model must learn to predict useful edges on its own.

| Model and set | Recover absent tokens | Recover omitted branches | Recover both kinds of miss | Paired 95% interval for both |
| --- | ---: | ---: | ---: | ---: |
| DSpine, math | 0.31% | 1.53% | 1.91% | 0.75% to 3.10% |
| Compact, math | 4.76% | 2.71% | 7.20% | 6.35% to 7.96% |
| Compact, 128 other replies | 6.62% | 2.45% | 8.84% | 8.36% to 9.32% |

Each percentage measures the expected reduction in Qwen calls under that intervention. The effects interact because a new start changes the misses encountered later. Timing, answer accuracy and the probability of learning each correction require additional experiments. Even an oracle choosing the best one-token intervention at every eligible Compact miss needs 1,440 calls on the math set. DSpine uses 454. Closing that gap requires larger gains in how many consecutive tokens Compact predicts.

The [math sensitivity analysis](recovery-effects-14457259.csv) and [Compact sensitivity analysis](recovery-effects-14457260.csv) also cover rates of 0.10, 0.50 and 1.00. The paired intervals use 10,000 resamples of whole replies within the original strata. They describe variation across prompts conditional on the saved answers and the intervention. The 512 training replies and the 128 development replies have separate rows. A second reconstruction for training matched every step and miss type across all 63,309 training starts. Both analyses share the same reference tree implementation.

## How Compact can avoid seven full-vocabulary corrections

Compact's original recursive search needs 2,468 Qwen calls on 64 training replies. The existing parallel search needs 2,588. A new method using the probabilities of several possible predecessors needs **2,470**. The result closes 118 of the 120 extra calls. The remaining question is whether the new method can produce its tree faster on the GPU.

### Why the predecessor matters

Suppose Compact first expects “a” and prepares the next list of tokens for that choice. If Qwen follows a branch that says “an”, the next list may omit an appropriate continuation. The example illustrates the decision. The counts below use actual Qwen token IDs.

At 815 first misses on the recursive path, Qwen had followed a different predecessor and the next token was missing from the list. Supplying the recorded predecessor to the original calculation restored the missing token in 456 cases, or 55.95%. The diagnostic uses the recorded predecessor. A live drafter has to estimate that predecessor before verification. The result isolates one reason a useful branch can end early.

The proposed method starts with 64 candidate tokens per position. Every token receives a score under each possible preceding token. The method propagates probabilities from the last confirmed token and keeps the 16 successors with the highest total probability at each position. During search, each edge keeps its own parent's conditional probability among all 64 successors. The search selects 31 candidate nodes for verification. The drafter uses one projection across the full vocabulary to produce its initial scores. All subsequent corrections operate on the smaller lists.

| Rule | Qwen calls | Restored tokens out of 815 | Longer steps at those misses |
| --- | ---: | ---: | ---: |
| Original recursive search | 2,468 | 0 | 0 |
| Original parallel search | 2,588 | 175 | 77 |
| Keep 16 using one path and preserve the original probabilities | 2,497 | 60 | 29 |
| Keep 16 using all paths and normalize over 16 | 2,487 | 289 | 150 |
| Keep 16 using all paths and preserve the original probabilities | **2,470** | 289 | 148 |
| Search all 64 candidates at each position | 2,468 | 457 | 148 |

The final two columns use the original starts. The call column follows each method's own path through the reply. The last row restores another 168 tokens compared with the proposed method. Both produce a longer step at 148 of those misses. Even when a useful token appears in a list, Qwen can accept it only if the tree retains the entire path to it.

### What the controls establish

Compared with the original parallel method, the proposed method saves **4.56%** of calls. The paired 95% interval spans 3.59% to 5.55%. Keeping the probability convention fixed, using all paths saves 27 calls over the single path, or 1.08% (0.50% to 1.67%). Keeping the selected tokens fixed, preserving their probabilities among all 64 successors saves 17 calls, or 0.68% (0.21% to 1.16%). Each estimate compares one control with the same final method.

Against the original recursive search, the proposed method wins on 23 replies, ties on 20 and loses on 21. The interval spans 0.99% more calls to 0.86% fewer. Assume prompt processing takes the same time. At the observed counts, the proposed method breaks even when its mean verification round takes 0.081% less time. A GPU measurement must include candidate selection, search, verification and updating the accepted prefix.

CPU job `14457495` ran revision `9b8f7ac`. The [counts](pool-totals-14457495.csv) and [comparisons](pool-effects-14457495.csv) cover 7,667 possible starts in the first training shard. The original trajectories agree at every start with job `14457260`. We resampled 64 replies in pairs within seven sources 10,000 times with seed 20261213. The [reproduction steps](../../../training/reuse/README.md#form-the-16-token-shortlist-from-a-larger-pool) include the two additional comparisons. The SHA-256 of the private input to those comparisons is `732cb260e419d1d615c0c72c31e8d4e49354da20f88818c96901a6150f57ed14`. The training replies support method development. The intervals describe variation across these replies.

## What changed Qwen’s answer on the CPU

We replayed the first disagreements among serial Qwen in our implementation, ordinary SGLang and native DSpine in SGLang. The 24 development questions yielded 28 distinct prefixes on 19 questions. We also checked the preceding positions and one midpoint for each of the five questions with identical answers. The [61 observations](qwen-cpu-positions-14455359.csv) use the same BF16 Qwen3-8B weights throughout.

| Position type | Positions | Histories reproduced by incremental Qwen | BF16 ties in either schedule | Winners changed by grouping | Winners changed on reproduced histories |
| --- | ---: | ---: | ---: | ---: | ---: |
| First disagreement | 28 | 19 | 20 | 6 | 2 |
| Preceding agreement | 28 | 19 | 0 | 0 | 0 |
| Midpoint of an identical answer | 5 | 4 | 0 | 0 | 0 |

Processing the full prefix at once changed six choices compared with adding answer tokens individually. Each change involved a tied score in at least one schedule. Recomputing the full model with the BF16 weights converted to FP32 changed 15 choices compared with the full BF16 pass. The FP32 gap between the two leading log probabilities ranged from 0.0076 to 0.2657 at the disputed positions. The smallest control gap was 0.3597. Selection on an observed disagreement favors small margins. These observations describe the selected positions on a CPU.

### A later disagreement can change the grade

On question 4187 the correct answer is 2,700. Job 14455737 repeated the eight original forced continuations from job 14455359 exactly. The [three schedules](qwen-cpu-schedules-14455737.csv) hold the input tokens fixed through the forced position. The incremental schedule processes the prompt, then adds one answer token at a time. The combined schedule reads the whole supplied sequence in one pass. The split schedule reads everything through the preceding token in one pass and then adds the forced token alone.

| Forced choice | Incremental | Combined | Split |
| --- | --- | --- | --- |
| Position 14, our serial Qwen | Wrong | Wrong | Wrong |
| Position 14, ordinary SGLang and native DSpine | Correct | Wrong | Wrong |
| Position 71, ordinary SGLang | Correct | Correct | Correct |
| Position 71, native DSpine | Wrong | Wrong | Wrong |

For the second row, Qwen produced the same tokens through position 46. At position 47 the incremental and split runs chose different tokens. Each score gap was 0.125. Both runs processed the last supplied token individually. A check triggered only by a tied score at the disagreement would miss this pair.

### Where the score difference arose

Job 14455870 varied the prompt computation and the grouping of the first 13 answer tokens. For the 89-position prompt control, we appended 13 tokens to the 76-token prompt and discarded the appended cache rows before continuing. Substituting two other suffixes of the same length preserved the stored prompt keys and values exactly. The test found no dependence on the identities of the discarded tokens. Changing the computation width from 76 to 89 positions changed the stored states.

The [final projection comparison](qwen-cpu-readout-14455870.csv) recomputes the output scores from the same saved BF16 hidden vector in each row. A positive margin favors the incremental run’s choice at token 47. A negative margin favors the split run’s choice.

| Prompt computation | First 13 answer tokens | BF16 margin | Margin with FP32 output projection |
| --- | --- | ---: | ---: |
| 76 positions | Individually | 0.125 | 0.07990 |
| 76 positions | As a block | 0.000 | 0.00154 |
| 89 positions, then crop | Individually | 0.125 | 0.07131 |
| 89 positions, then crop | As a block | −0.125 | −0.01174 |
| 89 positions together | Included in the same pass | −0.125 | −0.07262 |

With either prompt computation, grouping the 13 tokens reversed the BF16 choice. The final projection resolved one tie in favor of the incremental choice. It preserved the opposite winners for the two runs that had received different grades. The earlier computation therefore contributed to that disagreement. The native GPU experiments must establish whether the same mechanism affects the serving engines.

The [study instructions](../../../training/reuse/README.md#test-whether-a-common-prefix-leads-to-the-same-answer) describe the source checks, CPU interventions and paired GPU diagnostics.

### Which choice changed the question Qwen answered

The [eight controlled continuations](qwen-cpu-choices-14455926.csv) from job 14455926 separate the word choice from the saved internal states. Qwen received the same early input through token 14 under both schedules. It then reproduced every token through position 46 without intervention.

| Position | Supplied word | Incremental | Split | Next difference with the word fixed |
| --- | --- | --- | --- | --- |
| 47 | Jeremy | Correct | Wrong | 64 |
| 47 | he | Correct | Wrong | 71 |
| 71 | has | Correct | Correct | None |
| 71 | had | Wrong | Wrong | None |

Forcing the same word at position 47 left the grade difference intact. For the last two rows, both schedules received the same 70 prior tokens, including “he” at 47. At position 71 the incremental schedule tied “has” with “had” and chose “has.” The split schedule preferred “had” by 0.25 in log probability. For each forced choice the two schedules generated identical continuations.

With “has,” Qwen calculated the remaining amount of 2,700. With “had,” Qwen answered a question about the starting amount of 6,000. The position-71 intervention changed the grade under both schedules on this particular history. Agreement on the first differing word alone would leave the later numerical sensitivity unresolved. The experiment covers one selected arithmetic question on a CPU.

## Branching with our drafter and the released drafters

We train a drafter called Compact from scratch. We initialize its 68.3 million parameters randomly and freeze Qwen3-8B. [Job 14372475](a6000-14372475.csv) compares our original drafter at update 2,304 with its first branching variants on one RTX A6000. All five versions returned the same 2,146 tokens as serial Qwen, including the 128-token cutoffs. Each method matched ordinary Transformers on 10 of the 20 requests.

| Method | Tokens per second | GPU-seconds per 1,000 tokens | Verification calls |
| --- | ---: | ---: | ---: |
| Serial Qwen | 41.46 | 24.122 | 2,126 |
| Compact, original eager chain | 63.14 | 15.838 | 1,168 |
| Compact, captured chain | 65.29 | 15.316 | 1,168 |
| Compact, 15 candidates | 75.36 | 13.269 | 976 |
| DSpark, seven proposals | 137.70 | 7.262 | 454 |
| DSpine, 15 proposals | 151.21 | 6.613 | 408 |
| DSpine, 15 candidates | **168.90** | **5.921** | **358** |

For DSpine the tree considers the second and third choices at each possible fork and keeps 15 candidates in total. The captured chain records the drafter operations for GPU replay. Both chains need the same number of checks. The recursive tree saves 192 checks and 13.36% of GPU time per token compared with the captured chain. The tree saves 16.22% compared with the original eager chain and 44.99% compared with serial Qwen.

[Job 14373871](a6000-14373871.csv) tests whether the benefit of branching extends to both released drafters. The comparison covers 30 prompts, with two repeats and a 128-token cap. We hold the drafter weights and controlled Qwen implementation fixed within each pair.

| Method | Tokens per second | GPU-seconds per 1,000 tokens | Verification calls |
| --- | ---: | ---: | ---: |
| Serial Qwen | 41.55 | 24.069 | 6,232 |
| DSpark, seven proposals | 137.51 | 7.272 | 1,344 |
| DSpark, eleven proposals | 145.88 | 6.855 | 1,228 |
| DSpark, eleven positions and 31 candidates | 159.87 | 6.255 | 1,056 |
| DSpine, 15 proposals | 158.31 | 6.317 | 1,150 |
| DSpine, 15 positions and 31 candidates | **180.06** | **5.554** | **956** |

At fixed depth the 31-candidate tree saves 8.75% of GPU time per token for DSpark and 12.08% for DSpine. Summing both repeats for each prompt, the tree saves time on 25 of 30 prompts for DSpark and 26 for DSpine. The listed methods agree on all 6,292 tokens. Each matches Transformers on 44 of 60 requests. Nineteen of the 30 answers reach the length limit.

All drafter timings in these tables use the project decoder. The `native_same` column checks agreement with Transformers. Native DSpine requires a separate measurement with Tencent's plugin in SGLang. The DSpark comparison uses DeepSpec and vLLM. Use the [native evaluation protocol](../../../training/reuse/README.md#compare-each-change-with-the-released-implementation-and-ordinary-qwen) to measure those implementations.

## Cost of writing the Qwen attention cache

The attention cache holds vectors for the tokens Qwen has processed. Qwen reads those vectors when it checks the next proposals. We combine normalization, positional rotation and storage in one GPU kernel. We also test whether scheduling several matrix products together saves time. Crossing the two changes lets us measure each separately.

[Job 14389766](l40-14389766.csv) times one Qwen verification step on an L40. Each row gives the mean time for five repetitions of the same step. Each prefix has six orders of the three implementations. For each prefix we take the median of the six measurements. The six prefixes range from 19 to 1,212 tokens. For the 31-candidate tree with halved scores, the mean of these medians fell from 25.939 to 24.997 ms. This comparison includes both implementation changes. The SHA-256 of `complete.json` is `8f6b4023fbf82f541f182b7b3f53352079f6b097dfb924095d60361816f8eb75` at revision `8358cc4`.

[Job 14391128](l40-14391128.csv) measures the whole request on the same L40. Each method generated 2,146 tokens across ten prompts and two repeats. Six prompts reached 128 tokens. The second repeat reverses both prompt and method order. The controlled serial answers match every method. Both repeats and all four implementations agree on each accepted path for a given proposal rule. The SHA-256 of `requests.jsonl` is `4f4cd34a1bc77a35536cd1103b23d63a4dbc3d6b3868ce62e14de204adff07eb` at revision `1998275`.

| Method | Original GPU-s per 1,000 tokens | Grouped projections | Fused cache writes | Both changes |
| --- | ---: | ---: | ---: | ---: |
| Serial Qwen | 24.485 | 24.417 | 23.739 | **23.683** |
| DSpine, 15 proposals | 6.440 | 6.461 | **6.276** | 6.292 |
| DSpine, 31 candidates | 5.624 | 5.634 | **5.484** | 5.486 |
| DSpine, 31 candidates with halved scores | 5.362 | 5.363 | **5.219** | 5.222 |

For the last row, fusing cache writes alone raises throughput from 186.50 to 191.60 tokens per second. GPU time falls by 2.66%. Grouping projections alone raises GPU time by 0.012%. All ten prompts benefit from the fused cache writes. Omitting any single prompt gives savings between 2.63% and 2.70%.

With the same fused cache writes, serial Qwen produces 42.12 tokens per second, the chain reaches 159.35 and the unscaled tree reaches 182.34. Halving the scores reaches 191.60 on prompts used to develop the ranking rule. The same-card comparisons measure the project decoder. We assess completion quality and time per correct answer on a separate scored workload.

The `scheme` column uses `original`, `grouped`, `cache` and `fused` in table order. The `fused` label denotes both changes. In the policy names, `t20` divides the scores by two before ranking branches. The `order` column records the zero-based position of a method within a repeat. The export removes device identifiers, tokens and output digests.

```bash
python3 -m training.reuse.export_verifier "$verification_directory"
```

## Time per correct answer on one L40S

[Job 14391272](l40s-14391272.csv) tested eight GSM8K development questions from the training split. Two questions came from each question-length quartile. Each method generated two answers per question. The 16 attempts per method produced 3,822 tokens, all responses ended naturally, and all final numbers were correct. Each method returned the same token sequence for each question. The saving therefore comes from shorter generation time.

| Qwen cache writes | Proposal rule | Tokens/s | GPU-s per 1,000 tokens | GPU-s per correct answer | Qwen checks after prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Serial Qwen | 41.55 | 24.068 | 5.749 | 3,806 |
| Original | DSpine chain | 339.99 | 2.941 | 0.703 | 342 |
| Original | DSpine tree | 383.16 | 2.610 | 0.623 | **294** |
| Original | DSpine tree with halved scores | 380.45 | 2.628 | 0.628 | 296 |
| Fused | Serial Qwen | 42.87 | 23.326 | 5.572 | 3,806 |
| Fused | DSpine chain | 349.96 | 2.857 | 0.683 | 342 |
| Fused | DSpine tree | **394.12** | **2.537** | **0.606** | **294** |
| Fused | DSpine tree with halved scores | 391.38 | 2.555 | 0.610 | 296 |

With fused writes, the tree used 9.6975 GPU-seconds for 16 correct answers. The serial decoder took 89.1516 seconds and the 15-position chain took 10.9212 seconds. The 31-candidate tree saved 89.12% against serial Qwen and 11.20% against the chain. The tree used less time than the chain on seven of eight questions. Holding the tree fixed, fusing the cache writes saved 2.78%.

We resampled questions within each length quartile 10,000 times with both repeats together. The 95% interval for savings against the chain extends from 8.14% to 13.89%. Keeping the scores unscaled saved 0.70% compared with halving the scores. Its interval extends from −0.60% to 2.09%. The intervals describe this small development sample. All methods use our controlled decoder. A separate run measures the native SGLang implementations on the same GPU within that allocation.

The run used revision `a357127`. The SHA-256 of `controlled/timing.jsonl` is `9f44fd4acc8f3133bc684aa50a552a89c1b1eae2fd1e61bbfe23b8f67b8528ff`. The [attempt exporter](../../../training/reuse/README.md#reproduce-the-public-measurements-for-scored-answers) checks the originals and removes the generated text.

### Timing DSpine depth on a single L40

[Job 14392293](l40-14392293.csv) measures the first eight GSM8K questions on an L40. Each of twelve methods runs twice per question. The second repeat reverses the question order and the method order. We decoded every attempt and checked the final answer against the screened panel. All 192 attempts ended naturally and scored correctly. Each method returned exactly the same 3,834 tokens as serial Qwen in this allocation.

| Method with fused cache writes | Checks | Tokens per second | GPU-seconds per 1,000 tokens | GPU-seconds per correct answer |
| --- | ---: | ---: | ---: | ---: |
| Serial Qwen | 3,818 | 42.73 | 23.400 | 5.607 |
| DSpine, one chain of 15 | 340 | 349.66 | 2.860 | 0.685 |
| DSpine, tree with depth 15 | 292 | 392.68 | 2.547 | 0.610 |
| DSpine, tree with depth 23 | 244 | 459.89 | 2.174 | 0.521 |
| DSpine, compute 31 and allow 15 | 288 | 393.18 | 2.543 | 0.609 |
| DSpine, compute 31 and allow 23 | 244 | 459.26 | 2.177 | 0.522 |
| DSpine, tree with depth 31 | **240** | **466.67** | **2.143** | **0.513** |

Each tree has 31 candidates with the original scores. At depth 23 the GPU spent 8.337 seconds on 16 correct attempts. The separate 15-position pass took 9.764 seconds. Depth 23 saved 14.61% of the time with a paired 95% interval from 11.67% to 17.30%. Every question ran faster. Holding the 31-position pass fixed and changing the search limit from 15 to 23 saved 14.39%.

Depth 31 achieved the highest observed throughput. It ran 10.92 times as fast as controlled serial Qwen and saved 25.07% of GPU time against the 15-position chain. The measured saving against depth 23 was 1.45%. Three questions improved and five took longer. The interval for savings ranges from −1.60% to 4.68%. Depth 23 remains the primary comparison with depth 15 on the other 24 questions. We resample questions by length group, keeping both repeats together.

The eight input sequences, warmup inputs, Qwen weights and DSpine weights match job 14391272 on the L40S. Only one of the eight answers has identical token IDs across those two jobs. The runs differ in device, code revision and experiment profile. Each device has its own serial baseline. The direct comparisons with native SGLang DSpine and ordinary SGLang use separate allocations that time all relevant methods together.

The L40 run used revision `81b3732`. The SHA-256 of `controlled/timing.jsonl` is `4fc91c13a83278a3635dbbed87588a6282c28babc451bc7f7369b11d2ead5faf`. The export includes the remaining variants with halved scores.

## Branch rankings on 64 additional conversations

We chose a score divisor of two after seeing results for 30 prompts. In that replay, DSpine needed 447 Qwen checks with halved scores and 479 with the original scores. We fixed both rankings before generating answers for another 64 conversations. For each of the new prompts, Qwen generated a single greedy answer on CPU. We replayed every policy on those tokens. The [paired counts](ranking-14389737.csv) record how many calls Qwen would need after prefill. Sixty-one answers reached the 128-token limit.

| Drafter | Chain from the same shortlist | 15 candidates | 15 with halved scores | 31 candidates | 31 with halved scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSpine, depth 15 | 1,303 | 1,180 | 1,180 | 1,064 | **1,044** |
| DSpark, depth 11 | 1,412 | 1,269 | 1,320 | **1,200** | 1,217 |

Doubling the score divisor saved 1.88% of checks for DSpine at width 31. Nineteen conversations improved, 19 required more checks and 26 tied. The paired 95% bootstrap interval for savings extends from −0.30% to 3.85%. With DSpark, the change increased the number of checks by 1.42%. The interval for savings extends from −3.14% to 0.15%. We keep the unscaled ranking as the reference.

Widening the unscaled tree from 15 to 31 candidates reduced checks by 9.83% for DSpine and 5.44% for DSpark. For DSpine the wider tree improved 57 conversations and tied on seven. For DSpark it improved 36, tied on 26 and took more checks on two. These exploratory comparisons leave room for the additional cost per verification step. A timed run measures that cost.

The `shortlist` column uses the highest-scoring next token from the same candidate grid at each step. The other columns identify tree width and temperature. The original ranking uses `t1`. The `t2` ranking divides scores by two before normalizing each set of choices. For the intervals, resample the 64 conversation groups with replacement 10,000 times using seed 20261213. In each draw, divide the total checks for the new rule by the total for its control. Subtract that ratio from one and multiply by 100.

Jobs 14389735 and 14389736 generated the two halves. Job 14389737 paired them at revision `d18d913`. The data check traced 20,717 generated turns through 55 source exports. Training and validation shared 27 source exports. Across 18,618 training turns and 2,098 validation turns, we found zero shared turn, conversation or group identifiers and zero identical prompt token sequences. One generated turn fell outside the retained splits. The check covers exact overlaps in the local data. Similar wording and prior exposure in released models remain possible.

## More positions with the same number of candidates

[Jobs 14390049 and 14390050](dspine-depth-14390049-14390050.csv) at revision `c5d9500` replay 30 development answers across ten benchmarks. They measure the number of Qwen checks after prefill. The first ten answers came from an earlier GPU experiment and the other twenty from CPU generation. Twenty-one of the thirty token sequences match the later controlled A6000 run.

| DSpine proposal | Compute 15 | Compute 31, use 15 | Compute 31, use 23 | Compute 31, use 31 |
| --- | ---: | ---: | ---: | ---: |
| One chain | 570 | 570 | 554 | 552 |
| Tree with 31 candidates | 479 | 478 | 465 | 464 |
| Same tree with halved scores | 447 | 447 | 434 | **433** |

The two forward passes produced identical first 15 greedy choices at 2,997 of 3,117 starts. They preserved every candidate at 1,214 starts and every transition score at 195. The last three columns keep the longer pass fixed to isolate the effect of permitting longer paths.

At the original score scale, moving from depth 15 to 31 saved 14 of 478 checks. Fourteen answers improved, five needed more checks and eleven tied. The reduction is 2.93% with a paired 95% interval from 1.11% to 4.68%. The first ten answers supplied eleven saved checks and the other twenty supplied three. Moving from 23 to 31 saved one check. Its interval for savings spans −0.43% to 0.82%. We resampled three prompts per source with replacement across 10,000 draws using seed 20261213. The results motivate timing a separate 23-position forward pass.

The `original` columns use the shorter pass. The `cut15`, `cut23` and `full31` columns all use the longer pass. The SHA-256 values for the private files `paths.jsonl` are `76eb1057bbab6bd85b07a48086cd6388d11a66126defd6545a9e44c63d5c0208` and `dd8924b1a72a585aaff4176e15811e620e649a22c9f73cf0bb29f64f3f7424d4`, in job order.

### Depth and previous text on eight complete arithmetic answers

[Job 14392260](math-transfer-14392260.csv) recovered Qwen's causal hidden states on CPU using all eight completed answers from L40S job 14391272. We evaluated every method on the same 1,911 tokens. Each prediction used only the committed prefix. The counts below include the calls after prefill. Each call covers at most one more token than the proposed path length.

| Method | Original tree | Search the current prefix | Also search proposed branches | Extend at maximum depth |
| --- | ---: | ---: | ---: | ---: |
| Compact, depth 7 | 496 | 470 | **468** | 497 |
| DSpark, depth 11 | 195 | 195 | **194** | **194** |
| DSpine, depth 15 | **146** | 148 | 148 | 147 |

Compact's branch lookup saved 5.65% of checks. Seven questions improved and one tied. The paired 95% interval spans 4.50% to 6.85%. The same lookup saved one call for DSpark and cost two for DSpine. These counts leave the cost of the search open.

| DSpine, 31 candidates | Compute 15 | Compute 31, use 15 | Compute 31, use 23 | Compute 31, use 31 |
| --- | ---: | ---: | ---: | ---: |
| Original scores | 146 | 146 | **120** | 121 |
| Halved scores | 149 | 149 | 127 | **123** |

Holding the longer computation and the original scores fixed, depth 15 reached 16 tokens in 86 of 146 checks. With depth 23, 63 of 120 checks advanced more than 16 tokens. All eight questions used fewer calls. The saving was 17.81% with a paired 95% interval from 14.07% to 21.23%. We resampled two questions within each of four length groups 10,000 times with seed 20261212.

Both short and truncated computations needed 146 calls, yet their step lengths differed on two questions. The GPU required 147 checks per repeat with the original depth-15 tree. The CPU replay took one fewer check on question 3. We use these measurements to select experiments. A timed comparison must include the actual cost and numerical behavior of each pass.

For the remaining 24 questions, the primary comparison uses separate 23-position and 15-position passes with the same 31-candidate tree, original scores and fused Qwen verifier. The primary outcome is GPU-seconds per correct answer. We also compare with the chain, serial Qwen, native DSpine and ordinary SGLang. The 31-position cuts explain changes in path length at fixed proposal cost. They serve as secondary comparisons.

The replay used revision `726cb3a`. The SHA-256 of `progress.jsonl` is `f650969fa152997a82e46ac822fd9488d1fa112923e94e77fab03f6a2af32933`. The [paired exporter](../../../training/reuse/README.md#compare-reuse-and-depth-across-the-three-drafters) checks each input, answer and stopping decision before exporting counts.

### Choosing depth on each arithmetic check

[Job 14392481](math-depth-routes-14392481.csv) replays the same 1,911 tokens from the eight L40S answers. Each row uses a separate forward pass with the indicated depth. Each column limits how many candidates Qwen checks together. The number in a cell counts verification calls after prefill. Each fixed pass uses the original scores.

| DSpine proposal | 15 candidates | 31 candidates | 47 candidates | 63 candidates |
| --- | ---: | ---: | ---: | ---: |
| Depth 15 | 163 | 146 | 147 | 140 |
| Depth 23 | 163 | 122 | 118 | 118 |
| Depth 31 | 163 | 121 | 113 | **110** |
| Adaptive depth | | 130 | | |

The 15- and 31-position passes at width 31 reproduced every advance from job 14392260. The separate 23-position pass needed 122 checks. A 31-position pass truncated to 23 needed 120. Using the separate passes, depth 23 saved 16.44% of the checks at depth 15. All eight questions improved. The paired 95% interval spans 13.38% to 19.58%.

The switching rule starts at depth 15. When the preceding check advances by at least 16 tokens, the next pass uses 23 positions. Otherwise it uses 15. The rule selected 62 short passes and 68 long passes and switched 51 times. It saved 16 checks against depth 15 and added eight against depth 23. Five questions took more checks than fixed depth 23, two took fewer and one tied. The interval for the increase spans 0.79% to 12.03%. To beat depth 23 at equal prefill cost, the rule must reduce average time per check by more than 6.15%. If each long check costs the same and switching is free, the 62 short checks must each save more than 8/62, or 12.90%, on average.

Widening the depth-31 tree from 31 to 63 candidates saved 11 checks. Six questions improved and two tied. The paired interval for the 9.09% saving spans 4.20% to 14.29%. At equal prefill time, a 63-candidate check could take up to 10% longer before the saving disappears. At depth 23 the allowance falls to 3.39%. The wider trees require their own GPU implementation and timing. A wider tree can change the next starting token, so a local improvement can increase the number of later checks.

We resampled pairs of questions within each length quartile 10,000 times with seed 20261212. The replay used revision `4153bca`. The SHA-256 of the private file `paths.jsonl` is `1e832fe9329a559ec74e89096b2d8be7ab885d0e5556f0e2b5bc08f2859c0aa7`.

### How lookup and depth transfer across 64 conversations

[Jobs 14392263 and 14392264](conversation-transfer-14392263-14392264.csv) evaluated all three drafters on the same 8,061 tokens. Three conversations ended naturally. The remaining 61 reached 128 tokens. Each method proposed 31 candidates for Qwen to check in parallel. The replay matched the earlier prompt, answer, length and stopping decision in every case. It also reproduced every advance of the three original trees and both previous Compact lookup rules.

| Drafter | Original tree | Search the current prefix | Also search proposed branches | Extend at maximum depth |
| --- | ---: | ---: | ---: | ---: |
| Compact, depth 7 | 2,900 | 2,728 | **2,695** | 2,901 |
| DSpark, depth 11 | 1,200 | 1,206 | 1,202 | **1,192** |
| DSpine, depth 15 | 1,064 | 1,066 | 1,066 | **1,058** |

Searching after a proposed branch saved Compact 205 calls. The same rule cost each released drafter two calls. We also tested extending paths that reached the last predicted position. The method looks for the final three to eight tokens of a proposed path in the confirmed text. A match lets it reuse up to four subsequent tokens from that text. The added nodes displace other candidates. This rule saved DSpark eight calls and DSpine six. The 95% paired intervals for savings span 0.08% to 1.33% for DSpark and 0.00% to 1.29% for DSpine. A small search cost could erase either saving.

| DSpine with a fixed 31-position pass | Allow 15 | Allow 23 | Allow 31 |
| --- | ---: | ---: | ---: |
| Original scores | 1,064 | 1,023 | **1,020** |
| Halved scores | 1,042 | 1,008 | **1,002** |

At the original score scale, allowing 23 positions saved 3.85% of calls. The paired interval spans 2.29% to 5.76%. Thirty-three conversations improved, four took more calls and 27 tied. Allowing all 31 positions saved three further calls. The interval for that additional saving spans −0.30% to 1.00%. The shorter 15-position pass with halved scores required 1,044 calls in the earlier experiment. The longer pass truncated to 15 required 1,042. We keep both results because the pass shape can alter the scores.

We resampled 64 conversations with replacement 10,000 times using seed 20261213. Each draw kept all policies together. These intervals describe the same development conversations used in earlier comparisons. Replaying the answers measures verification work. GPU timing must include proposal, search and verification.

The replay used revision `726cb3a`. The SHA-256 values for the two private progress files are `b1f65792eca3005be1799b882159f400b18f7ae5f037969e2902d5558828bc63` and `18f863115ad952646f1c784c8f95332b2433a3e43a4e6290d1bbad5ab6e1ce53`, in job order.

### How the depth and width results change on mixed prompts

[Jobs 14392482 and 14392483](mixed-depth-routes-14392482-14392483.csv) replayed 3,147 output tokens on 30 answers. Twenty answers contain 128 tokens. We held the prompts, answers, DSpine weights and scoring rule fixed. Each cell counts Qwen checks after prefill. Each increase in width keeps the smaller tree's paths at a given starting point.

| DSpine proposal | 15 candidates | 31 candidates | 47 candidates | 63 candidates |
| --- | ---: | ---: | ---: | ---: |
| Depth 15 | 523 | 479 | 455 | 443 |
| Depth 23 | 522 | 465 | 445 | 432 |
| Depth 31 | 524 | 461 | 444 | **431** |
| Adaptive depth | | 470 | | |

At width 31, depth 23 saves 2.92% of checks against depth 15. The paired 95% interval spans 1.30% to 4.54%. On the eight arithmetic answers the reduction reaches 16.44%. Doubling the verification rows from 32 to 64 at depth 23 saves 7.10% here and 3.28% on arithmetic. The rows include the anchor. Eighteen mixed prompts require fewer checks, one requires more and eleven tie. At equal prefill cost the wider pass can take up to 7.64% longer per call on this sample. Extending it from 23 to 31 positions saves one further call across all 30 answers.

Comparing 31 positions and 63 candidates with 15 positions and 31 candidates changes both choices. The combination saves 10.02% of checks with a paired interval from 8.79% to 11.41%. Twenty-six prompts improve, three tie and one regresses. The saving in checks gives an upper bound of 11.14% on the extra average time per check at equal prefill. Actual request times remain open.

The adaptive rule uses 417 short passes and 53 long passes. The rule switches 57 times and takes five more checks than fixed depth 23. If long passes cost the same and switches are free, a short pass must save more than 5/417, or 1.20%, on average. The corresponding threshold was 12.90% on the arithmetic sample.

The original CPU study uses the active context length. Here we replay the fixed allocation of the live implementation. The prompt, answer and length hashes match every earlier example. With 31 candidates the sequence of advances differs on ten answers at depth 15 and eight at depth 31. The depth-15 total stays at 479. The depth-31 count falls from 464 to 461. All comparisons in the table use the fixed allocation.

We resampled three prompts within each of ten sources 10,000 times with seed 20261213. Run `python3 -m training.reuse.route_summary "$first" "$additional" --contrasts` on both result directories in that order. The replay used revision `4153bca`. The SHA-256 hashes of the two path files are `523b35e588c7aa663372d2f481bfd22cb59c9d590414b9c2db3d989afac1ce92` and `a6b02f68a3b416466d3195e691670cff6c91f0101b5753b270fee7c8d8e3c51d`.

## Ranking and reusing previous text with our drafter

We keep Compact's weights at update 2,304 and use the same 256 validation windows throughout. Each window begins at a fixed point in a conversation. We count consecutive correct proposals up to the first error or the end of a seven-token block. The [branching comparison](compact-rank-14390489.csv) changes how we allocate candidates. The [history comparison](compact-copy-14390561.csv) allows earlier text to supply candidates within the same tree size.

| Proposal rule | 15 candidates | 31 candidates |
| --- | ---: | ---: |
| Rank complete paths | 430 | 483 |
| Rank complete paths with halved scores | 405 | 451 |
| Copy one following token | 441 | 491 |
| Copy a continuation of the current text | 488 | 539 |
| Also query with promising branches | **500** | **556** |

The original single chain matched 293 tokens. The earlier recursive tree matched 406 at width 15. Ranking entire paths raised that count by 24. Increasing the width to 31 added 53 more. Halving the scores at width 31 lost 32 matches.

To copy a continuation, we find the longest recent phrase of up to eight tokens that occurred earlier. We copy up to four following tokens from text that Qwen already processed. The last row also lets the first four ranked nodes extend the query. For example, a proposed word can complete a phrase that appears earlier in the prompt. The search can then propose what followed that phrase. Each copied token occupies one of the same 31 positions, and Qwen verifies every candidate.

At width 31, branch queries and copying improved 39 windows and hurt four relative to path ranking alone. Across all windows, 73 additional matches give a mean gain of 0.285 tokens per window. The exploratory paired 95% interval runs from 0.188 to 0.391. Relative to copying from the current text alone, the additional queries supplied 17 matches. These windows informed development. Testing whole sequences establishes how often a running decoder revisits useful phrases. Measuring GPU time also accounts for lookup and tree construction.

### Verification calls on the same 64 conversations

[Job 14390587](compact-checks-14390587.csv) at revision `201677f` uses the same checkpoint at update 2,304. We verified the prompt and answer hashes against jobs 14389735 and 14389736. All 64 pairs matched. Qwen produced 8,061 tokens, including the first token of each answer during prefill. Sixty-one answers reached the 128-token limit.

| Proposal rule | Qwen checks after prefill | Checks saved relative to the original chain |
| --- | ---: | ---: |
| Original seven-token chain | 3,886 | 0.00% |
| Recursive tree with 15 candidates | 3,243 | 16.55% |
| Ranked paths with 15 candidates | 3,107 | 20.05% |
| Ranked paths with 31 candidates | 2,900 | 25.37% |
| Halved scores with 31 candidates | 2,986 | 23.16% |
| Earlier text with 31 candidates | 2,728 | 29.80% |
| Earlier text and proposed branches with 31 candidates | **2,695** | **30.65%** |

At 31 candidates, the history search with branch queries saved 205 checks compared with path ranking alone. Fifty conversations improved, four required more checks and ten tied. The reduction is 7.07% with a paired 95% interval from 5.02% to 9.42%. Querying with the proposed branches alone accounts for 33 of the 205 saved checks. The incremental reduction is 1.21% relative to copying from the current text. Its exploratory interval extends from 0.65% to 1.83%. Both intervals use the same conversation bootstrap as the released models above.

Each rule starts the next round where its own previous round ended. A rule that advances farther can encounter a harder continuation. Assume equal prefill time and constant time per check for each method. The branch queries save time if each check costs less than 2,728 / 2,695 times the simpler lookup. That leaves 1.22% for the extra work. The GPU measurements need to include the search and all tree changes. The SHA-256 of the source file `progress.jsonl` is `29e0dabb05bec0d2072a054268ac99c031b0210204be99e5561eb837f29431da`.

## How much does learned retrieval help at update 256?

On 256 additional conversation groups, the original Compact matched 152 consecutive tokens in total. Adding a learned weighted sum of earlier Qwen states raised the total to 192 when each state supplied its own key. A key determines how strongly a query attends to that state. Pairing each state with an earlier key gave 188. Both variants used the same eligible history, 68,517,888 trainable parameters and one initialization. Each has 263,168 more parameters than the original Compact. The two retrieval models isolate the choice of key. The comparison with the original includes the extra parameters.

The [paired replay from job 14390027](compact-history-14390027.csv) uses the frozen features and greedy targets from 14371435. The five Compact pilots used 256 updates on the same 2,048 turns and 3,235,040 input tokens. The cap limits sampled starting positions per turn. Overlapping predictions count as separate training labels. We report the sum of correct leading tokens up to the first error in each window. Each window contains at most seven tokens. Two windows have only one eligible token.

| Drafter | Cap | Training labels | First of 256 | First two of 254 | Consecutive matches | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Compact | 64 | 897,637 | 97 | 35 | 152 | 0.594 |
| Spread starts | 64 | 897,637 | 98 | 35 | 150 | 0.586 |
| Earlier key | 64 | 897,637 | 122 | 40 | 188 | 0.734 |
| Same key and value position | 64 | 897,637 | 124 | 42 | 192 | 0.750 |
| Original Compact | 512 | 5,923,351 | 129 | 40 | 191 | 0.746 |
| Released DSpark | | | 231 | 201 | 1,097 | 4.285 |

We drew 10,000 paired bootstrap samples of whole conversation groups. Relative to the original 64-start model, same-position retrieval gained 0.156 matches per window. The exploratory 95% interval spans 0.063 to 0.254. The first-token rate rose by 10.55 percentage points with an interval from 5.47 to 15.63 points. The two-token rate rose by 2.76 points with an interval from −0.79 to 6.67 points. The difference between earlier and same-position keys was −0.016 matches per window with an interval from −0.105 to 0.074.

The comparison with the 512-start model gave a difference of 0.004 matches per window for same-position retrieval. Its interval spans −0.109 to 0.113. These intervals describe variation across the reused panel. Further tests need to measure variation across training runs and the cost of retrieval during generation. The full comparison also needs to explain why DSpark matches both tokens on 201 windows while the same-position pilot matches them on 42.

To reproduce the CSV, pass the original and replay directories to `training.reuse.paired.load` in that order. Call `summarize` with `reference="prefix-256"` and `trials=10000`, then call `export`. The direct comparisons use `prefix-matched-512-256` and `prefix-same-row-64-256` as references.

### First-token coverage on 256 new conversation groups

Compact proposes up to seven tokens after Qwen confirms a prefix. A tree can use several candidates for the first token. The [development study](compact-width-effects-14394204.csv) suggested that reading earlier Qwen states helps Compact choose those candidates. We fixed an eight-choice test before scoring the next 256 groups. The [protocol](../../../training/reuse/README.md#test-first-token-coverage-on-further-conversation-groups) describes the sampling rule, checksums and commands.

Job 14394607 traced 20,717 turns to 55 generation exports. Training and validation draw from 27 of the same exports. The exact turn, conversation, group and tokenized prompt checks found zero intersections between the two splits. We excluded the 439 distinct groups in 448 earlier examples. The new sample spans seven sources and retains short continuations. These checks establish separation by identity within the local collection. Related problems can still share wording.

Job 14394646 on ins019 tested twelve checkpoints at update 256. All used the same 2,048 training turns. The original and the two models with extra parameters sampled up to 64 starts per turn. The dense control used up to 512. A current-state adapter matches the parameter count of the learned history read. Each cell counts how often the list includes Qwen's first continuation token across the same 256 groups and three initializations.

| Model | One choice | Two | Four | Eight | Sixteen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Compact | 276 | 348 | 406 | 462 | 502 |
| Current-state adapter | 269 | 347 | 399 | 447 | 502 |
| Dense training | 311 | 375 | 441 | 496 | 533 |
| Learned history read | 311 | 406 | 490 | 562 | 625 |

With eight choices, the history model covered 73.18% of first tokens and dense training covered 64.58%. The primary difference was 8.59 percentage points. The paired 95% interval spans 4.30 to 13.02 points. At seeds 42, 43 and 44, the history model covered 185, 188 and 189 out of 256. Dense training covered 172, 163 and 161. Averaging over those fixed initializations, 48 groups improved, 24 declined and 184 tied. We drew 10,000 samples of whole groups with replacement. The interval describes variation across groups for these fitted models.

The unrestricted 31-candidate tree can choose its own number of first tokens. The history model gained 66 matches at position one and 20 at position two. Dense training gained 25 across the remaining five positions. The average path length rose from 1.329 to 1.409. The estimated difference was 0.079 matches per start with an interval from −0.016 to 0.176. The result supports broader first-token coverage. A GPU test must measure how often these gains save Qwen calls and how much the read costs per answer.

Recomputing Qwen's history and generating the reference one token at a time changed nine of the 256 continuations. The eight-choice counts were 560 and 493. The difference of 8.72 percentage points had a 95% interval from 4.43 to 13.15 points. Both protocols use the same examples.

The [per-window data](compact-confirm-windows-14394646.csv) reproduce the input to the [paired estimates](compact-confirm-effects-14394646.csv), [seed totals](compact-confirm-seeds-14394646.csv) and [reference agreement](compact-confirm-references-14394646.csv). Job 14394646 ran revision `ab9ff81`. The SHA-256 of `matches.csv` is `b459ee3b6c644f1a8006c498a13c5532651d3c4d1032c7bcc05b995b987a54f6`.

### Which Qwen computation changes the ranking result?

The 8.59-point gain above uses the recorded history and the recorded Qwen reference. Recomputing the states and targets together gave 8.72 points. Job 14395159 on ins021 measures the effect of each change. For a given history, the score is identical under both references whenever both continuations agree. The job reproduced all 216 original measurement rows on the nine differing continuations and scored each prediction against the other reference.

| States supplied to Compact | Qwen reference | History read | Dense training | Difference in percentage points | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Recorded | Recorded | 562 | 496 | 8.59 | 4.30 to 13.02 |
| Recorded | Streamed | 562 | 492 | 9.11 | 4.69 to 13.67 |
| Recomputed | Recorded | 560 | 497 | 8.20 | 3.91 to 12.63 |
| Recomputed | Streamed | 560 | 493 | 8.72 | 4.43 to 13.15 |

The eight-choice lead falls by three matches when only the states change. It rises by four when only the references change. The net effect is one additional match in 768 attempts. Each comparison uses the same 256 groups and three fitted initializations. These paired checks measure sensitivity to the computation. Generalization to a new task remains open. The intervals for the difference in consecutive matches with 31 candidates all include zero.

The [four paired comparisons](compact-cross-levels-14395159.csv) give the sums, differences and intervals. The [changes by model](compact-cross-changes-14395159.csv) count gains and losses. The [216 rescored rows](compact-cross-swapped-14395159.csv) preserve the history label in `protocol`. Each uses the opposite reference. The [reproduction procedure](../../../training/reuse/README.md#separate-changes-to-the-history-from-changes-to-qwens-reference) describes the integrity checks.

### What the learned retrieval contributes at inference

[Job 14392564](retrieval-ablation-14392564.csv) changes the history read while holding the trained weights fixed at update 256. For each of the five models we reproduced the original chain and base match counts on all 256 additional windows. The base prediction omits the correction for the preceding token. We then ranked paths in trees with 15 and 31 candidates.

| Model and history read | Chain | 15 candidates | 31 candidates |
| --- | ---: | ---: | ---: |
| Original Compact, 64 starts | 152 | 257 | 286 |
| Original Compact, 512 starts | 191 | 295 | 334 |
| Earlier key, learned weights | 188 | 306 | 343 |
| Same position, learned weights | **192** | **326** | **355** |
| Same position, contribution set to zero | 121 | 217 | 239 |
| Same position, uniform mean | 152 | 248 | 284 |
| Same position, latest eligible state | 116 | 202 | 229 |

For the same-position model, switching off the extra read lost 71 consecutive matches on the chain. The loss averaged 0.277 per window with a paired 95% interval from 0.160 to 0.398. With 31 candidates the loss averaged 0.453 matches per window with an interval from 0.352 to 0.559. The learned weights improved 86 windows and hurt four relative to disabling the read. They also improved 59 windows and hurt seven relative to a uniform mean at the same width. We used 10,000 paired draws with seed 20261213.

The learned read contributes after training. Removing a component from a trained model also changes the inputs to the final normalization. We need a separate trained control to measure the effect of spending the same parameters on a different transformation. Complete decoding also needs to include the time to retrieve states and rank branches.

The experiment used revision `afb023e`. The SHA-256 of the exported summary is `79fc4259fb9e007c3655bac3f23306e35fcd1203699cf0943ecfdce62c214ffa`.

### Test whether Compact can copy a token using the learned history weights

[Job 14393674](compact-votes-14393674.csv) on ins040 used the same retrieval checkpoint as job 14392564. At update 256, the learned read combines earlier Qwen states into a vector. We tested whether the same weights also identify a token worth predicting. Each earlier state voted for the token at its position or the next confirmed token. The votes for repeated tokens add together. Each additional score equals the total vote times the natural logarithm of 16. A vote of one multiplies that token's odds against a token with zero votes by 16 before rounding. Equal weights over the same positions provide a control.

| Additional signal | Chain matches | Matches with 15 candidates | Matches with 31 candidates |
| --- | ---: | ---: | ---: |
| Original retrieval | 192 | 326 | 355 |
| Equal weights on tokens at those positions | 194 | 327 | 357 |
| Learned weights on tokens at those positions | 196 | 324 | 356 |
| Equal weights on successors | 194 | 327 | 358 |
| Learned weights on successors | 183 | 317 | 354 |

[Paired differences](compact-votes-14393674-changes.csv) use one window from each of 256 conversation groups. We resample whole groups 10,000 times with seed 20261213. The largest chain gain amounts to four matches. Four windows improve and three decline. The mean change per window is 0.016 and the 95% interval runs from −0.023 to 0.066. Using the learned weights on successors costs nine matches. With successor votes, the learned weights give the correct first token a unique lead on 15 windows. The original chain already matches that first token on 13 of them. We retain the original retrieval model for timing. These exploratory intervals describe this checkpoint on a reused development set.

### What changes when we fold the output matrix

[Job 14392894](compact-folding-14392894.csv) replays all 256 additional windows using the same original Compact weights. Each unmodified chain reproduces the previous match length from job 14392844. The [projection test](../../../training/reuse/README.md#measuring-projection-rounding-in-compact) uses the identity in NarrowSpec, Section 2.3, with a separate normalization factor for each slot. We compute the narrower matrix once and store it in BF16. It adds 311,164,928 bytes alongside Qwen's original 1,244,659,712-byte output matrix.

| Vocabulary calculation | Original chain | Best-first tree of 31 | Keep the chain in the tree |
| --- | ---: | ---: | ---: |
| Direct | 293 | **483** | 480 |
| Folded | 293 | **483** | 480 |

Each entry sums consecutive matches. The two chains match Qwen for the same number of tokens on every window. Against the direct tree, the folded tree gains one match on one window and loses one on another. The paired 95% interval for the mean change spans −0.012 to 0.012 additional matches per window. We drew 10,000 paired samples of the 256 groups with seed 20261213.

The equal totals hide changes in the proposals. The first token agrees on 254 windows. All seven agree on 234. The two trees share 7,741 of 7,936 paths. Only 117 windows keep the entire set of paths. In real arithmetic the two calculations are equivalent. Different rounding points in BF16 explain why we check the resulting sequences.

The direct tree improves 123 windows against the chain and loses one token on one window. It contains all seven guesses of the original chain on 27 windows. Protecting the full chain in every tree displaces 697 positions across 256 windows. The rule recovers one match on the affected window and loses four across three others. We retain best-first selection for the live tests.

This CPU comparison measures agreement at recorded starts. The separate GPU test includes the original and folded chain, the original and folded tree, native Compact and ordinary Qwen. It measures matrix preparation and isolated projection time separately from complete requests. Revision `6497a90` produced the CSV with SHA-256 `d8aad6055a20ba94fec3cef2852d68dbdfa139e466f880b95c1e36321f73d902`.

## Does Compact benefit from a context-dependent correction?

Compact predicts seven positions at a time. Its original correction for a preceding token uses the same scores wherever that token occurs. We train two alternatives. One scales the 128 intermediate values in the correction using the preceding token. The other computes its scales using the predicted state at the current position. Both start with a scale of one. Each has 68,779,008 trainable parameters. The [training procedure](../../../training/reuse/README.md#condition-the-predecessor-correction-on-the-current-context) describes the calculation.

CPU jobs 14390449 and 14390450 trained the two models on ins013. Both used seed 42 and 2,048 replies in the same order. We checked all 256 updates. Each pair used the same number of prediction starts, the same number of valid labels and the same sum of training weights. The first update had the same measured loss. Each model saw 129,260 starts and 897,637 valid labels.

[Job 14390451](compact-gates-14390451.csv) compared both models with the original Compact on ins013. The selection set contains 128 windows. The additional set contains 256 windows, one per conversation group. Two of those windows have a single token. The final column counts consecutive matches across the additional set.

| Method | Selection total | First of 256 | First two of 254 | Additional total |
| --- | ---: | ---: | ---: | ---: |
| Original | **71** | 97 | 35 | 152 |
| Preceding token | 67 | 102 | 36 | 166 |
| Current context | 63 | **103** | **38** | **169** |

The context gate gains 0.066 matches per additional window against the original. Its paired 95% interval spans 0.016 to 0.125. The token gate gains 0.055 with an interval from 0.004 to 0.109. Both changes add 524,288 parameters. The comparison between gates isolates the source of the scale. Context helps on ten windows and hurts on eight. Its mean advantage is 0.012 matches per window. The interval runs from −0.031 to 0.059. The difference in first-two agreement is 0.79 percentage points, with an interval from −0.78 to 2.37.

The selection windows favor the original model. We keep all three checkpoints fixed at update 256. The estimates use 10,000 paired resamples of the conversation groups with seed 20261211. They describe reused development groups at one initialization. The recorded greedy continuations measure agreement. Complete generation also depends on the time required to score and verify each proposal.

The gate training and replay use revision `630302e`. The SHA-256 of the paired comparison is `594248cca989a114ff69dae7b2fa5a22c803a73c6f7c7f7fa862c164b2957366`.

### Does the gain survive branching?

[Jobs 14392940, 14392941 and 14392942](compact-gate-trees-14392940-14392942.csv) reran the three models on ins013. Each reproduced all 256 original first-token outcomes, chain match lengths and match lengths with the correction removed. We changed the number of candidates at fixed checkpoint and fixed score scaling. Both tree widths use the same best-first search. Each entry counts consecutive matches across the 256 windows.

| Method | Chain | 15 candidates | 31 candidates |
| --- | ---: | ---: | ---: |
| Original Compact | 152 | 257 | 286 |
| Preceding token | 166 | 262 | **288** |
| Current context | **169** | **266** | 284 |

The context gate gains 17 matches on the chain and nine at 15 candidates. It loses two at 31 candidates. The difference between the gates also changes direction. The context version leads by three on the chain and trails by four at 31 candidates. The first replay compares search policies within each checkpoint. Job 14393009 pairs the individual windows across all three models.

With the original model, increasing the number of candidates from 15 to 31 adds 29 matches. The mean gain per window is 0.113, with a paired 95% interval from 0.074 to 0.156. The same change adds 26 matches with the token gate and 18 with the context gate. These differences give us a reason to test both search widths during development. The comparison measures fixed histories and leaves the cost of live generation open.

The jobs used revision `6497a90` and 10,000 paired resamples with seed 20261212. The combined CSV has SHA-256 `0c52118e8454901c7150a477aabe51b65d12a73571a46f5468b8b42bdb815c97`.

### Which gains does the original tree already cover?

[Job 14393009](compact-gate-pairs-14393009.csv) compared all three models on the [same windows](compact-gate-windows-14393009.csv) on ins013. The context gate gains 0.066 matches per window over original Compact on the chain. At width 31 the difference is −0.008, with a paired 95% interval from −0.063 to 0.047. Switching from the chain to the tree reduces the estimated advantage by 0.074 matches per window. The interval for the change runs from −0.137 to −0.012. The change in the advantage and the advantage at width 31 answer separate questions. The data leave both gains and losses at width 31 plausible.

The context gate improves the chain on 15 windows, adding 23 matches. The original tree reaches the entire improved chain length on 12 of those windows. It covers 17 of the 23 additional positions. On those same 15 windows, the context tree still gains nine matches over the original tree. Across the 236 tied chains it loses nine. Across the five worse chains it loses two. These differences account for the net loss of two at width 31.

This exploratory analysis uses revision `d517911` and 10,000 paired resamples of the same 256 development groups with seed 20261213. The intervals hold the three checkpoints at initialization 42 fixed. The comparison file has SHA-256 `0c8ff553f14db00cfba3002792473c1796868d8dea2d1a1693913835345314d0`. The window file has SHA-256 `6e8268d155c787cff714f9501fcc9b6749dbde231376d4556832d58b7e6b21a8`.

## First reuse experiment

On the shared RTX A6000, fresh DSpark delivered 112.11 tokens per second. The two-check reuse policy delivered 112.47. All 20 pairs matched each other, and both approaches matched ordinary greedy Qwen on 10 of 20 pairs. Resampling ten prompts with repeats together gives a 95% interval of 0.990 to 1.014 for the rate ratio. The sample supports a tie. The rule skipped eight drafter calls in 442 verification steps.

The first compact model reached 35.83 tokens per second against 30.89 for Qwen on its training card. Ten of 20 outputs matched serial Qwen exactly. This checkpoint needs an independent comparison against released weights on a common device.

## Columns

- `prompt` numbers the exposed prompts by their first appearance in the serial reference. The first ten cover one example per benchmark. Prompts 11 to 30 add two more per benchmark. `repeat` starts at zero. Pair on both columns.
- `seconds` covers prompt processing through returned token IDs with GPU synchronization. Sum `output_tokens` and divide by summed seconds. The reciprocal times 1,000 gives GPU-seconds per thousand output tokens on the allocated card.
- `verifier_steps` excludes prefill. Subtract the first token per request before computing tokens per verification. `accepted` excludes bonus and correction tokens.
- `skipped_drafter_passes` counts reused suffixes. `reused_first_hits` counts those with at least one accepted guess. `full_seven` counts seven-position rounds where all guesses matched.
- `native_same`, `serial_same` and `block_same` indicate exact output matches to Transformers, the run's serial reference and the eight-row dummy control. In the first two allocations the first two references coincide. Job 14370945 uses a separate fixed-order serial reference. An empty block field means that the allocation lacked the dummy control. `native_first_difference` uses zero-based positions and stays empty for a match.

See the [experiment protocol](../../../training/reuse/README.md) for the models, limitations and regeneration commands.

## Why the longer study includes the full head

[The fixed-answer CPU screen](extension-14370998.csv) evaluated 1,064 continuation positions across ten exposed prompts. The seven-position model needed 224 simulated verifier calls. Opening all 15 queries to each other raised the count to 231. Holding the first seven neighborhoods fixed and letting later queries see earlier extra positions reduced the count to 198. Eight prompts improved and two tied. This choice retained 7,372 of 7,448 original draft tokens across the isolated starting positions. Rounding can still alter individual predictions.

Repeating the last score vector for the remaining steps needed 212 calls. The extra queries must beat that cheap extension. Restricting the candidate set to 64 per position increased the 198 calls to 213. The GPU comparison therefore includes the full head and a separate restricted version. The primary follow-up compares `stair-15-full` against `fresh`. Compare also with `open-15-full`, `read-15-full`, `tail-15-full`, `last-15-full` and `stair-11-full`. These choices follow the CPU evidence. A separate panel must confirm any discovery.

The file identifies each prompt by public source. The variant columns count simulated calls. The final three columns give the original token count and the two numbers of retained predictions. The study assumes fixed answers. Only the GPU timing can establish whether longer rounds improve speed.

## Can reuse reduce GPU time when every method gives the same answer?

Job 14370945 runs Qwen with a fixed order for the operations that depend on the number of rows. Each of the six speculative methods returned the same token sequence as this serial Qwen on 20 of 20 requests. All six also agreed with the eight-row control. The serial reference agreed with Transformers on seven of ten prompts, each repeated twice. The paired speed comparison applies to the fixed-order implementation.

Fresh DSpark used 464 drafter calls and 464 verification rounds. The two checks allowed reuse in 18 of 468 rounds, so the drafter ran 450 times. Reuse therefore saved 14 calls across the same answers and required four more verifications. Fresh DSpark used 8.644 GPU-seconds per 1,000 tokens. Selective reuse used 8.654. Resampling whole prompts gives a 95% interval of 0.985 to 1.014 for the throughput ratio. We found no measurable gain.

## Why the public replacement run scored 296 and 293

[Jobs 14392844 and 14392845](compact-rounding-14392844-14392845.csv) used the same release, PyTorch 2.9.1, 16 CPU threads and the same two Compact checkpoints. Both used the same stored features from job 14371435. The Xeon replay reproduced every common metric of job 14385264 for both models on all 384 windows. The EPYC replay did the same for job 14372413. The comparison below uses the 256 additional windows.

| CPU | Original Compact | Public replacements | Second score gap on the changed window |
| --- | ---: | ---: | ---: |
| Xeon Platinum 8460Y+ | 293 | 293 | −0.0625 |
| EPYC 7643 | 293 | 296 | 0.0000 |

Each total sums consecutive matches up to the first error in each window. On one window, the public replacement model matched the first token on both CPUs. The second score gap subtracts the best competing score from the score of Qwen's token. The EPYC calculation tied two candidates. The smaller token identifier belonged to Qwen's choice. Compact then predicted the next two tokens correctly. The Xeon calculation gave a higher score to the competing token. Four matches became one.

After the full replay, we changed the arithmetic for this window. On the Xeon, disabling oneDNN reproduced the EPYC hashes for the public replacement model's memory, predicted states and second score vector. On the EPYC, switching to PyTorch's math attention implementation changed the second gap to −0.0625. Promoting the same BF16 weights and inputs to FP32 gave a gap near −0.08069 on both hosts. These interventions identify sensitivity to numerical implementation. The three-match advantage from public replacements depends entirely on the tie in the original comparison.

The runs used revision `6c7fd76`. The [replay instructions](../../../training/reuse/README.md#reproducing-a-cpu-disagreement) specify both checkpoints and the affected window. The export gives panel totals only for the original arithmetic. Each other row describes one window.

## Where does the compact model first lose tokens?

[The validation comparison](paired-14371435.csv) uses commit `cee8f2a`. The selection sample has 128 cuts from 119 conversation groups. An additional sample has one cut from each of 256 other groups. The CPU run fed every model the same prefix. Qwen supplied the greedy continuation after the cut. For the separate forced prediction score, Qwen and the drafter both saw the preceding tokens from the stored answer.

At update 1,024 the compact model predicted the first token correctly on 148 of the 256 additional cuts. DSpark matched 231. The compact model matched both initial tokens on 65 of 254 eligible cuts. Given the stored history, the model matched Qwen’s choice at the second position on 99 of 254 cuts. The two measures use different histories. DSpark scored 201 and 220. The compact model needs a stronger prediction at each position even when we supply the preceding token. Training the two objectives for the same number of updates will let us compare the objectives.

Each row gives one model and metric. `matched_prefix` counts consecutive greedy matches, with a maximum of seven. `base_prefix` uses the scores before the previous-token adjustment. `prefix_j` requires j consecutive matches. `forced_j` measures the prediction at j given the stored history. Each denominator counts eligible cuts for that metric. `rank_le_k` counts ties at the best possible rank. The last four columns give the mean difference from the reference, its 95% interval and the number of paired group resamples.

## Does the one-way mask work on other prompts?

[The second CPU replay](transfer-14371660.csv) uses the other 20 development prompts and 2,053 starting positions. The source revision is `9ff888c`. The seven-position DSpark model took 443 simulated rounds. With the one-way mask and 15 positions, the count fell to 399. Sixteen prompts improved, three tied and one needed two more rounds. Unrestricted extension took 465 rounds. Repeating the seventh set of scores took 421.

The same mask reduced DeepSpec DFlash from 502 rounds to 475. The original 15-guess DFlash checkpoint has its own weights and training history. We compare that checkpoint separately in the GPU runs.

Each row gives one policy on one fixed answer. `full_blocks` counts rounds that delivered a complete draft and the bonus token. `same_first_seven` counts starting positions at which all seven guesses match the original draft. The masked DSpark extension retained those seven guesses at 2,021 out of 2,053 starting positions. The protected variants recompute the original seven and then use them to start the extra predictions. The 11-position control truncates the 15-position result. The GPU experiment also evaluates an actual 11-position forward pass.

## Do the new training examples follow greedy Qwen?

[The data check](alignment-14371717.csv) compares 128 public training examples and 128 local training examples, one per group. The source revision is `0fb2255`. Each pair shares a source dataset and uses different prompts. We sampled a starting position in each answer and checked up to seven stored tokens against Qwen. Qwen saw the stored history before each prediction.

The [public dataset](https://huggingface.co/datasets/wingchiuloong/OpenPerfectBlend-Qwen3-8B-Regen) lists greedy Qwen3-8B generation. Our local runs used temperature 0.7. Across eligible windows Qwen matched all seven labels on 78 of 125 public examples and 87 of 124 local examples. The difference mixes prompt choice, generation settings and inference software. We keep the 55,936 screened public examples separate from the frozen corpus. Every original validation group has a prompt match in the public source, which limits what a comparison with released weights can establish about generalization.

## How does the loss affect consecutive matches?

[The checkpoint comparison](paired-14371945.csv) adds three sets of weights to the [original validation replay](paired-14371435.csv). Job 14371945 used revision `c4b6dda`. The paired intervals resample conversation groups. Each model sees the same Qwen features and the same starting positions. The runs share the initialization, order of examples and sampled positions.

At update 1,024 the model that gives more weight to early predictions matched the first token in 148 of 256 additional examples. Equal weighting produced 135 matches. The two models matched both initial tokens in 65 and 56 of the 254 eligible cases, respectively. The mean number of consecutive matches rose from 0.945 to 1.020. The 95% interval for the difference runs from −0.008 to 0.160 tokens.

At update 1,536 the first model averaged 1.105 consecutive matches. Qwen's first token ranked below the first 16 choices in 41 of 256 examples. DSpark missed one in 256 by that criterion. Even a verifier that explored all 16 choices at the first position would need Qwen to supply a correction in those 41 cases.

## What did four extra predictions buy?

On the original ten prompts, the 11-position one-way mask increased DSpark throughput from 116.34 to 121.78 tokens per second. The two methods produced the same 2,146 output tokens across 20 requests. The longer proposal reduced verification calls from 464 to 426 and GPU time from 8.596 to 8.212 seconds per 1,000 tokens. The paired 95% bootstrap interval for the throughput ratio is 1.010 to 1.104. We looked at several lengths on this panel. The interval describes the selected comparison.

The 11-position proposal ran faster on six prompts. MATH-500 and AIME together saved 0.52 of the 0.82 seconds gained overall. The unrestricted 15-position proposal reached 110.68 tokens per second. The 15-position one-way mask reached 126.75, with 18 of 20 responses matching the serial verifier. We excluded that rate from the comparison of identical answers.

[The fixed-prefix replay](drift-14371738.csv) ran without a drafter at revision `7f94f72`. We supplied the same 1,064 prefixes at each width. Processing eight rows at a time reproduced all 1,064 serial token choices and 331 complete score vectors. Sixteen rows reproduced 1,062 choices and 263 complete score vectors. A tie changed the selected token on the news summary and GSM8K. Each CSV row reports positions starting at zero in the generated answer. When several positions differ, the remaining fields follow the same order.

[The second replay](drift-14372150.csv) used revision `562a566`. A new attention kernel reads keys in the order of the answer on every branch. It passed the isolated comparison against serial attention on all 160 synthetic rows. Full Qwen still selected four different tokens at each of widths 8, 12 and 16. The test stopped the job before timing.

## Can the verifier process the same prefix at different widths?

[The layer check](drift-14372201.csv) uses revision `a9f9d8b`. A 32-position trace of the news example found the first change in the normalization after attention. With chronological attention, the first change moved to the normalization of the keys. Fixing the reduction for each normalization row removed both discrepancies. Changing the activation alone left the latter discrepancy in place.

With the fixed reductions, widths 8, 12 and 16 reproduced the one-row states and logits at every one of 1,064 positions. The serial implementation selected a different token from ordinary Transformers at nine positions over five prompts. The order check concerns internal agreement within our verifier. The branching graph in this revision was recorded before the normalization change. We exclude its branch timings and add a separate comparison with serial decoding at every node and after cache compaction.

## How many verification rounds can a branching draft save?

Job 14371861 compared the original DSpine chain with a 15-node tree at the same width. The tree permits one departure from the highest-scoring choice. From that point it follows the new branch's highest-scoring continuation. On this first screen, the tree returned 136.95 tokens per second. DSpark returned 114.34. Both methods reproduced all 20 answers from the serial control in that run. The corresponding GPU times per 1,000 output tokens were 7.302 and 8.746 seconds.

DSpine and xPress produced 130.61 and 135.34 tokens per second respectively. Both agreed with the serial control on 18 of 20 requests. Each of the ten prompts appears twice. This run uses the original arithmetic and predates the layer check. We need a common verifier for the direct comparisons with these methods.

## What did the final compact checkpoint learn?

The run with more weight on the early predictions finished 2,304 optimizer updates. It processed 18,432 turns and 8,105,875 valid training labels including overlapping windows. On the training card, greedy decoding with the selected drafter returned 46.88 tokens per second. It matched the native reference on ten of 20 requests. The run supplies a training diagnostic. A comparison of the objectives requires the same verifier, card and update count.

[The final prefix-model replay](paired-14372197.csv) compares weights on 256 separate conversation groups. The mean number of consecutive matches was 1.230 at update 2,048 and 1.145 at update 2,304. The paired 95% interval for the earlier checkpoint's advantage runs from −0.008 to 0.191 tokens. The training rule selected the final checkpoint on the original 128 turns. At that checkpoint the model matched the first token in 155 cases and both initial tokens in 77 of 254 eligible cases. Released DSpark averaged 4.285 consecutive matches.

## Recorded chains with the revised verifier

[Job 14372201](a6000-14372201.csv) ran the ten original prompts twice. Each chain below reproduced all 2,146 tokens from the serial control. Five of the ten answers differed from ordinary Transformers. Each time includes prompt processing. The 128-token cap limits the comparison to short responses.

| Method | Verification rounds | Tokens per second | GPU-seconds per 1,000 tokens |
| --- | ---: | ---: | ---: |
| Serial Qwen | 2,126 | 41.43 | 24.135 |
| DFlash, original 15 positions | 600 | 107.22 | 9.327 |
| DSpark, 7 positions | 454 | 137.73 | 7.261 |
| DSpark, 11 positions | 416 | 145.59 | 6.869 |
| DSpark, 15 positions | 414 | 142.98 | 6.994 |
| DSpine, 15 positions | **408** | **151.40** | **6.605** |

Adding four positions to DSpark saved 5.40% of GPU time. We [enumerated the paired bootstrap](prompt-intervals.csv) over ten prompts, keeping both repeats together. The 95% interval spans 1.09% to 11.88%. Omitting any one prompt leaves a time saving between 3.38% and 6.46%. The comparison with DSpine goes in the other direction. Eleven-position DSpark used 3.99% more GPU time, with a 95% interval from 1.39% less to 13.39% more. These intervals measure variation across ten development examples. Adding four more positions saved only two more rounds across 20 requests and increased total time. DSpine led the eligible chains. The comparison uses our common verifier. A comparison with an optimized serving system requires a separate run.

The earlier [30-prompt comparison](a6000-14371726.csv) used the original arithmetic. DSpine, xPress and DSpark each reproduced 54 of the 60 serial outputs. We retain that run for diagnosis. The tree graphs in job 14372201 also fail the agreement criterion because the verifier captured them before applying the normalization setting.

## Branch selection and cache movement

The [first ten prompts](frontier-14372308.csv) required 196 simulated rounds with the DSpine chain and 179 with a 15-node tree. On the [other twenty](frontier-14372307.csv), branching reduced the count from 374 to 345. Eleven prompts improved, eight tied and one regressed. At unchanged prefill time, the tree can spend up to 8.41% more per round before the saving disappears. These prompts already contributed to development.

The restricted search permits one departure from the best choice along each path. It can take the second or third token at that departure. Independent best-first search reached the same total number of rounds on each prompt. The two policies advanced different distances at 19 of the 3,117 possible starting positions. A separate bound certifies that the restricted search retained the highest-scoring 15 prefixes at 2,913 of those positions under the draft probabilities. The target can favor a different set of tokens.

Sorting the retained rows by path leaves the common prefix in place. On the [twenty-prompt replay](movements-14372372.csv), gathering every accepted row copies 1,915 rows over 325 cache updates. Under the original order, 147 rows change locations. Path order moves 126 rows across 61 updates. The [first ten](movements-14372371.csv) also include a temperature sweep. All comparisons here fix temperature at one.

The [A6000 kernel test](tiles-14372314.csv) passed all 320 synthetic row checks. Sharing the common history across queries reduced the median time for one attention call from 26.21 to 15.10 microseconds at a prefix length of 512. At 48 tokens it fell from 12.85 to 12.24 microseconds. Packing a 15-node tree with two alternatives took 115.10 microseconds on a synthetic table. The full request also pays for obtaining the table, verifying the branches and updating the cache.

## Training and the seven-position proposal

The [public-data continuation](a6000-14371935.csv) replaces 1,407 of the final 2,856 training turns after update 1,947. We held the source, answer length and sampled offsets fixed for each substitution. The training-card comparison used the selected public-data checkpoint at 2,048 updates. It matched 80 of 128 first tokens, compared with 79 at update 2,304. The original training run selected the final checkpoint. We compare the two at 2,304 for the following validation results.

The [paired replay](paired-14372236.csv) and [repeat on a common CPU worker](paired-14372413.csv) gave the same main result. Mean consecutive agreement moved from 1.145 to 1.156. The 95% interval for the change runs from −0.074 to 0.102. Both runs matched the first two tokens in 77 of 254 cases. Some earlier checkpoints showed small changes in ranks and conditional scores across CPU runs.

[The within-answer comparison](exposure-14372224.csv) followed 188 training answers between updates 1,536 and 2,304. First-token agreement rose 14.89 percentage points at sampled positions and 2.66 points at unsampled positions. Sampled positions began 6.38 points lower. The difference in gains for consecutive matches was 0.133 tokens with a 95% interval from −0.043 to 0.298. These figures describe one training pass.

[The readout check](readout-14372398.csv) grouped the 256 additional cases by how often the correct token appeared at the start of a sampled training window. The model matched 6 of 47 tokens seen at most 32 times and 149 of 209 more frequent tokens. Released DSpark matched 34 and 197 respectively. The frequency groups also differ in content and teacher confidence.

[The compact tree comparison](compact-tree-14372411.csv) held the prediction depth at seven and reproduced every greedy proposal in the recursive control. Seven verification nodes raised mean consecutive matches from 1.145 to 1.430. Fifteen nodes raised the mean to 1.586, a gain of 0.441 tokens with a paired 95% interval of 0.348 to 0.543. Released DSpark still reached 4.285 with its original chain. The replay measures matches on fixed histories. It leaves the GPU cost of the extra work open.

## What unrestricted search changes

The [best-first comparison](best-14372847.csv) used revision `cdf1a52`. An independent check of the unscheduled children confirmed the highest-scoring prefixes at all 3,117 starting positions for both 15 and 31 nodes. The test uses the draft probabilities. The reference answer determines how many of those prefixes Qwen can accept.

On the 20 additional development prompts, both 15-node trees needed 345 rounds. Our restricted tree moved 126 cache rows across 61 updates. Ordering the unrestricted tree to minimize the largest number of contiguous runs along any path moved 127 rows across 63 updates. The one-row difference leaves little room for a saving from cache placement alone. The restricted tree guarantees at most two runs. With unrestricted search, 2,000 of 2,053 trees met the same bound. Every accepted path that required a cache update fit within two runs.

At 31 nodes, both methods took 310 rounds on these prompts. A 31-node round can take up to 11.29% longer than a 15-node round at equal prefill time. Only 1,268 of the 2,053 unrestricted trees guaranteed two runs for every path. Three accepted paths needed more. On the original ten prompts, unrestricted search needed 169 rounds and the restricted search needed 171. The GPU comparison measures the time to select, verify and commit these proposals.

## Complete answers on separate questions

We drew eight questions per length quartile from the [GSM8K training split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c). Job 14372867 checked the fixed order against the earlier development prompts, both local splits and all 55,936 retained public examples. The check excludes a normalized question match or a run of 12 shared words. It replaced 14 of the initial 32 questions within their original quartiles. The final panel passed before generation. The check covers the project material we scanned. We cannot establish what the released models saw in training.

The complete-answer comparison charges all generation time to the method, including failed attempts. A correct response must stop within 2,048 output tokens and give the expected number in its last box. The denominator for GPU time per correct answer counts only successful attempts. We report answer agreement separately for each engine and calculate paired speed ratios only for identical outputs.

## How many more positions does the drafter see?

The [paired substitution experiment](crossover-14372999.csv) compared 256 pairs of answers. The two continuations started from the same checkpoint. For each pair, one continuation saw the original turn and the other saw its replacement. At sampled positions the model that saw the answer matched 0.207 more consecutive tokens on average than its counterpart. The difference on separate positions in the same answers was −0.010. The estimated difference in gains was 0.217 tokens per window. A 95% interval from 5,000 paired draws spans 0.115 to 0.326.

The [coverage calculation](coverage-14373435.csv) counts the union of seven-token windows within each turn. The first 18,432 turns in the frozen order contain 14,498,356 answer tokens. The 64-start sampler exposes 5,625,881 distinct positions (38.80%). Raising the cap to 512 exposes 13,720,773 (94.64%). The number of training labels increases by a factor of 6.56 because windows overlap. The second 512-start rule requires an earlier assistant token, as in DeepSpec. Its coverage is 94.52%. These counts describe the samples available to a complete pass.

We also [repeated 64 training windows](fit-14373442.csv) from eight conversations for 256 updates on a CPU. We scored the draft against greedy Qwen continuations, stopping each count at the first error. The neighboring windows have disjoint labels. The last panel contains eight other conversations from the training split.

| Training histories | Loss | Repeated windows, out of 447 | Other positions in the same answers, out of 448 | Other conversations, out of 448 |
| --- | --- | ---: | ---: | ---: |
| Recorded | Original | 372 | 6 | 5 |
| Recorded | DSpark | 357 | 3 | 4 |
| Greedy | Original | 442 | 5 | 7 |
| Greedy | DSpark | 443 | 2 | 6 |

Sixteen of the 64 recorded windows differ from greedy Qwen in at least one predecessor. The greedy version refreshes the histories and labels together. Both losses fit almost every token after the refresh. Neither transfers well in this small test. We use a separate validation split for the larger fits.

## How much time can the extra branches take?

The [first ten responses](depth-14373438.csv) and [twenty additional responses](depth-14373439.csv) cover 3,117 starting positions. Each proposal follows its own route through the same answer. The recursive tree scores the two strongest alternatives to the leading token at each possible point of departure. A branch follows the most likely successor after its first departure. Each row below reports total verification rounds.

| Drafter and depth | Chain | 15 nodes | 31 nodes |
| --- | ---: | ---: | ---: |
| DSpark, 7 | 667 | 599 | 579 |
| DSpark, 11 | 606 | 551 | 522 |
| DSpark, 15 | 597 | 540 | 516 |
| DSpine, 15 | 570 | 524 | 481 |

At depth 11, a 15-node tree saved rounds on 19 prompts and tied on 11. With equal prompt processing time, a tree round could take up to 9.98% longer than a chain round before losing that advantage. DSpine still needed fewer rounds at each matched width. Its [search comparison](best-14372847.csv) separates the restricted trees above from unrestricted search.

The [width simulation](adaptive-14373488.csv) charges 100 units for a 15-node round and 100 plus the listed overhead for a 31-node round. We compare a fixed width with three decisions based on the extra probability mass covered by the larger tree. The first uses the current grid. The second uses the previous grid. The third starts the old grid again from the token Qwen just emitted. When the corrected token is absent or fewer than six old slots remain, the third rule uses the previous estimate. Both delayed rules use 15 nodes in the first round.

At an assumed 10% overhead, the corrected rule costs 1.37% more than the better fixed width for DSpine. The increase for DSpark at depth 11 is 1.87%. A calculation with access to the entire future answer could save 8.19% and 5.72%, respectively. That calculation gives a lower bound on replay cost. The simulation excludes the time needed to make the decision.

### How often the first seven guesses change

The [agreement counts](core-agreement.csv) answer two questions. Within each depth the recursive candidate table reproduces the dense chain at all 3,117 starts. Across depths, eleven positions reproduce the original seven guesses at 3,051 starts. Fifteen positions reproduce them at 3,060. The changes affect 21 and 20 of the 30 prompts, respectively. The attention pattern for the first seven queries stays fixed. The arithmetic can still differ when we change the number of rows.

We used the [recorded advances](advances-14370998.csv) from job 14370998 to separate the two effects. Each advance counts the matching guesses plus a correction or bonus token, up to the end of the answer. We hold the fifteen-position predictions fixed and stop after seven, eleven or fifteen guesses. Each policy starts its next round at the position it reached.

| First ten answers | Checks |
| --- | ---: |
| Original seven-position model | 224 |
| First seven of fifteen guesses | 223 |
| First eleven of fifteen guesses | 203 |
| All fifteen guesses | **198** |

At seven guesses the number of tokens returned changed at eight of 1,064 possible starts. The original route visited three of those starts. The [per-prompt counts](length-effect.csv) show a net saving of one check from changed predictions and 25 from letting the draft continue. A separate eleven-position forward pass on the same ten answers took 204 checks. These CPU replays use a different reference from the fixed-order GPU timing study.

### Choosing a length each round

The [length simulation](length-switch.csv) uses the same fifteen-position scores for all three lengths. A seven-position round costs 100 units. Each extra group of four guesses adds the amount in the first column. The rule starts at eleven. If the last round returned at least eight tokens, it uses fifteen next. If it returned at most three, the rule uses seven. Otherwise it uses eleven.

With three extra units per group, the best fixed length costs 20,909 units. The rule based on the previous round costs 20,816 units, a reduction of 0.44%. At equal costs the same rule adds 2.53%. The calculation gives the decision itself zero cost. A backward search with the entire future answer available could reduce 20,909 to 19,529 units. That result gives an upper bound on the saving in this simulation.

## How closely the reduced DSpine matrix matches the full projection

[CPU job 14395259](dspine-projection-14395259.csv) on ins021 used the released DSpine and Qwen3-8B weights. The experiment forces the same history through the full and packed versions. It compares the scores for each retained token at all 23 positions. The restricted tree can change whenever the list omits an alternative that the unrestricted computation would keep.

| Vocabulary entries | Packed calls | Retained scores | Different scores | Same tree as unrestricted DSpine |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 32 | 6,029,312 | 0 | 20 |
| 32,768 | 32 | 24,117,248 | 0 | 32 |

We start with 63 tokens and repeat with seven. Each of five selection rules makes four calls at each prefix and matrix size. Four rules use the whole vocabulary for their first call. Those 16 opening calls also reproduce the original tree. The remaining 64 calls agree with the full scores restricted to the same columns. The trees that change at 8,192 entries reflect the omitted vocabulary entries.

The result covers two forced histories on one CPU. The GPU implementation must repeat these checks before timing. The [procedure](../../../training/reuse/README.md#measure-actual-output-matrices-on-complete-dspine-requests) describes list construction, the complete-answer comparisons and the separate native controls. Job 14395259 used revision `833965b`. The SHA-256 of `checks.csv` is `1f2f0ecba8841236f6f75eaaa927183397d73967037e6e1929aad205808289cf`.

## How often can we rule out the rest of the vocabulary?

DSpark adds a position score and a correction that depends on the preceding token. We retain the top entries from both lists. Every excluded token scores at most the sum of the largest excluded score in each list. A winner strictly above that sum certifies the greedy choice for the recorded score matrices. A tie requires further work.

The [first ten prompts](bounds-14373121.csv) and [other twenty](bounds-14373416.csv) give 4,669 decisions in 667 seven-position DSpark blocks along the visited routes. Keeping 64 tokens per list recovered 4,653 winners and certified 4,552. With 256 per list we recovered 4,667 and certified 4,663. With 1,024 we certified all 4,669. The CPU check computed the full scores before masking. A serving implementation would also pay for indexing, list construction and fallback.

## What did search and cache maintenance cost?

[Job 14372781](search-14372781.csv) ran on the RTX A6000 in ins091 with device identifier `ac6c35a4`. Revision `92dc52f` captured each search in a CUDA graph. The table records 24 paired blocks of 20 graph launches after warmup. Each launch uses a single synthetic transition table. The measured interval includes normalization and tree construction. Draft generation, verification and committing the result take place outside the interval.

| Positions | Nodes | Fused best-first search (µs) | Restricted search (µs) |
| ---: | ---: | ---: | ---: |
| 7 | 7 | **5.68** | 102.55 |
| 7 | 15 | **9.37** | 105.52 |
| 15 | 15 | **9.42** | 130.25 |
| 15 | 31 | **22.84** | 128.31 |

Best-first search expands the most probable remaining prefix. Our restricted code permits one departure from the leading choice. The program sorts the resulting prefixes and lays out the winners by path. The timings compare two implementations. Fusion and search strategy both change.

On DSpine's recorded scores the GPU program reproduced the [CPU results](best-14372847.csv) byte for byte. At 15 nodes both strategies needed 524 verification rounds. At 31 nodes the counts were 479 for best-first and 481 for restricted search. At 15 nodes the search times differed by 0.121 ms. A constant difference of that size would save about 63 ms across 524 rounds.

We tested whether an unrestricted tree can also leave much of Qwen's key and value cache in place. The [cache replay](movement-14373870.csv) visits only the accepted rows that a later round needs. If the rows already occupy the next positions, we keep them. If the rows have one gap, we move the trailing segment. With two or more gaps we gather the path. The `copied` column counts destination rows. The `clone` column counts extra rows staged for overlapping writes.

| Drafter | Nodes | Rounds | Already in place | One suffix | Full gather | Destination rows written |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSpark, 11 | 15 | 547 | 334 | 153 | 30 | 415 of 2,995 |
| DSpark, 11 | 31 | 516 | 253 | 170 | 63 | 721 of 3,003 |
| DSpine, 15 | 15 | 524 | 380 | 95 | 19 | 301 of 2,943 |
| DSpine, 15 | 31 | **479** | 260 | 145 | 44 | 699 of 2,945 |

Each of the 30 answers has one final round that needs no later cache update. The number of rows written describes one operation in decoding. The same-device test compares the two cache policies under identical search and includes the full cost of returning each answer.

## Do discarded predictions help choose the next vocabulary?

We retained a fixed list of frequent answer tokens from the 18,432 training turns. Eleven-position DSpark also scores the last 512 input tokens. We add the 16 leading alternatives from each of 32 committed Qwen rows and a small set from the last verification. Qwen retains the full output vocabulary. Only token identifiers from the rejected suffix can enter the proposed list. They expire at the next update. The control uses 48 committed rows and reserves the same number of entries.

We reconstructed the discarded scores using the actual rejected sequences and the cache preceding the first error. We consulted the remainder of the recorded answer after choosing each proposal. The [first ten answers](offpath-14373990.csv) and [remaining twenty](offpath-14373991.csv) contain 3,117 possible starting positions. Each rule visits the positions it reaches through its own predictions. The fixed and 32-row counts on the first ten answers also match the corresponding [independent dense replay](vocabulary-14373604.csv) wherever both experiments include the same rule.

| Eleven-position DSpark | 8,192 frequent tokens | 32,768 frequent tokens |
| --- | ---: | ---: |
| Fixed list | 790 | 628 |
| Text and 32 committed rows | 659 | 615 |
| Text and 48 committed rows | 657 | 615 |
| Text, 32 committed rows and the rejected suffix | **636** | **607** |

The numbers count Qwen checks. Full DSpark needed 606 checks with the same eleven-position draft. At 8,192 entries the proposed list saves 21 checks against the longer history. Twelve prompts improve, sixteen tie and two need more checks. The first ten prompts account for ten saved checks. The next twenty account for eleven.

We kept the three prompts from each benchmark together and enumerated all 92,378 distinct bootstrap count vectors. The [paired estimates](history-intervals.csv) give a 3.20% reduction in checks with a 95% interval from 1.30% to 5.57%. Seven benchmarks improve and three tie. At 32,768 entries the saving is 1.30%, with an interval from 0.57% to 2.23%. Relative to the full chain, the smaller list needs a 4.72% reduction in average round time at equal prompt cost. The larger list needs 0.16%. Job 14374023 checked all 16 implementations against serial Qwen on a short CPU prompt and ran 32 projection checks.

## How large is each training gradient?

We [measured the gradient](gradients-14374047.csv) of each weighted term on the shared model parameters at initialization and update 32. Both evaluations use the same two batches from the training order. They contain 16 turns and 7,116 valid prediction positions, counting overlapping windows. We compute the norms before clipping. The token gradient adds the cross-entropy and distance gradients as vectors. The confidence calculation excludes the head's own parameters.

| Update | Batch | Cross-entropy | L1 distance | Tokens combined | Confidence | Cosine between token and confidence gradients |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 33 | 8.537 | 0.010 | 8.547 | 37.916 | 0.008 |
| 0 | 34 | 8.544 | 0.010 | 8.553 | 37.993 | 0.011 |
| 32 | 33 | 2.450 | 0.712 | 2.149 | 0.869 | −0.121 |
| 32 | 34 | 2.439 | 0.652 | 2.085 | 0.732 | −0.118 |

At initialization the confidence gradient is about 4.4 times as large as the token gradient. Its direction is nearly perpendicular. The ratio falls to 0.40 and 0.35 after 32 updates. These two batches motivate a training control. We use the same losses and train the same confidence head, stopping its gradient where the head reads the shared features. A separate validation replay will compare consecutive matches at the same update.

## How much does choosing the draft length help?

The [timings for each benchmark](length-choice.csv) sum both repeats of the same prompt. Each method produced the same tokens as fixed-order serial Qwen. The run alternated lengths within a model and timed the different models in separate groups on the same GPU.

| Prompts | Output tokens | DSpark 7 (s) | DSpark 11 (s) | DSpark 15 (s) | Best length in hindsight (s) | DSpine 15 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K, MATH500 and AIME 2025 | 768 | 3.778 | 3.035 | 3.102 | 2.998 | **2.525** |
| Other seven prompts | 1,378 | 11.804 | 11.705 | 11.907 | **11.608** | 11.649 |
| All ten prompts | 2,146 | 15.582 | 14.740 | 15.009 | 14.606 | **14.174** |

Extending the draft to eleven positions saved 0.842 seconds. Three math prompts account for 0.743 seconds, or 88.27% of the saving. They also account for 26 of the 38 checks saved. The other seven prompts show a combined saving of 0.84%. Each benchmark supplied one prompt, so these differences describe this panel alone.

For each prompt we took the DSpark length with the smallest total time across both runs. We gave this choice access to all three measured times and charged nothing for choosing. The resulting rate of 146.92 tokens per second still trails DSpine at 151.40. The calculation bounds the benefit of choosing one of these lengths once per request on this panel. Choosing a length each round would change the sequence of verification steps.

Run `python3 -m training.reuse.length_choice measurements/results/qwen3-draft-reuse` to reproduce the table.

## What can an earlier round contribute?

We tested two uses of earlier predictions on ten recorded answers. Both replays start with one token from Qwen and allow up to 127 more. Each policy reaches its own sequence of starting positions. The original seven-position proposals from jobs 14370841 and 14370998 advanced by the same amount at all 1,064 possible starts.

### Carrying an extra branch

We kept the fresh seven-token draft at every round. When a correction left unused guesses, we added one path to the next verification. We tried copying the unused guesses, applying the transition head again with the correction, and taking Qwen's predictions under the discarded inputs. We used only predictions for the remaining slots in the old draft. If the extra branch advanced farther, we discarded the other path and started the next round with a fresh draft alone.

| Additional branch | Checks | Checks with two paths | Longer matches from extra path | Additional tokens on those checks |
| --- | ---: | ---: | ---: | ---: |
| None | 224 | 0 | 0 | 0 |
| Copied guesses | 223 | 129 | 1 | 1 |
| Repaired guesses | **221** | 122 | 6 | 7 |
| Qwen predictions | 225 | 129 | 4 | 4 |

With repaired guesses, the decoder would need to add a branch in 122 rounds to save three checks. If ordinary checks have a constant cost, the additional work per branched round has to cost less than 3/122, or 2.46% of that amount. Using Qwen's predictions gained four tokens locally and cost one check overall. A longer advance changes where the next draft begins.

The [input advances](side-paths-14370841.csv) contain no token IDs. The [per-answer results](side-path-checks.csv) count each policy's own rounds. A separate column counts potential gains on the original trajectory. The [new tree built from current scores](depth-14373438.csv) used 203 checks at depth seven with 15 nodes. Its source run used separately computed scores, so this comparison describes the two replays.

### Estimating how far the next draft will advance

For each answer, we estimated the chance of matching each successive slot from the other nine answers. We updated those chances using the checks already completed for the current answer. A bonus token after seven matches tells us nothing about the eighth guess. The same principle applies at the end of an answer. Both the fixed and adaptive rules can shorten a draft when the known output limit is close.

At assumed costs of 100, 103 and 106 units for seven, eleven and fifteen guesses, the best fixed rule used 20,876 units. Giving the initial estimate the weight of four observations per slot reduced the total to 20,763. Four prompts improved and six cost more. The [sensitivity analysis](length-history.csv) varies both the assumed costs and the weight of the initial estimate. At the same prices, weights of one and sixteen both increased cost. The simulation holds all fifteen predictions fixed and charges nothing for choosing. It gives little support for spending time on this decision during decoding.

Run the following commands from the project root to reproduce the tables.

```bash
python3 -m training.reuse.side_path measurements/results/qwen3-draft-reuse
python3 -m training.reuse.length_history measurements/results/qwen3-draft-reuse
```

## How long does the compact drafter stay correct?

Each entry counts windows where the draft matches greedy Qwen through the indicated position. Summing the seven entries gives the total number of consecutive matches. The [complete table](prefix-decay.csv) covers all models in the [paired comparison](paired-14372413.csv). Every model starts with the same 256 validation windows.

| Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact at 2,048 | 159 | 81 | 42 | 18 | 9 | 4 | 2 | 315 |
| Compact at 2,304 | 155 | 77 | 39 | 15 | 6 | 1 | 0 | 293 |
| DeepSpec DFlash | 227 | 184 | 146 | 121 | 105 | 86 | 71 | 940 |
| DSpark | **231** | **201** | **165** | **150** | **133** | **116** | **101** | **1,097** |

The final compact checkpoint kept 77 of its 155 correct starts through the second guess. DSpark kept 201 of 231. An early mistake also removes every subsequent position from the count. The 728 missing matches after the first position include that effect.

Suppose an intervention leaves all 155 correctly started windows unchanged. Even if it recovered seven tokens on each of the other 101 windows, the total would reach only 293 + 7 × 101 = 1,000. The bound grants seven tokens even when Qwen stops early. Retraining can also improve the windows where the first prediction already succeeds.

### Supplying a token in a fixed draft

In job 14371435 the stored answer agreed with the seven greedy Qwen tokens on 166 of the 256 windows. We used this subset to recover the outcome of each prediction given the correct predecessor. For every window and model the first miss in the [recorded transitions](conditional-hits-14371435.csv) reproduced the measured consecutive match count. The subset favors histories that already agree with Qwen.

We fixed the position scores and supplied one correct token. The first calculation supplies the opening token. The second supplies the first mistake wherever it occurs. In both cases the drafter continues until the next error. Both [assisted totals](supplied-token.csv) include the token supplied. These calculations use the earlier compact checkpoint available in that job.

| Model | Unassisted | Supply opening token | Correct first error |
| --- | ---: | ---: | ---: |
| Compact at 1,024 | 193 | 289 | 443 |
| DeepSpec DFlash | 739 | 758 | 902 |
| DSpark | **835** | **860** | **1,011** |

The compact drafter frequently needs a second correction in the same block. A branch that resolves one disagreement still has to predict what follows it. We can test successive transitions at the later checkpoints by recording the rank of each greedy Qwen token after the preceding greedy token. We run that calculation after the model has finished proposing the entire block.

```bash
python3 -m training.reuse.on_path measurements/results/qwen3-draft-reuse
python3 -m training.reuse.on_path measurements/results/qwen3-draft-reuse --aligned
```

## Can the previous tree tell us when to branch?

We saved DSpine scores for three answers from job 14371827. At each start the drafter scored sixteen candidates for each possible predecessor. We can change how much verification work goes to alternative continuations while preserving the highest-scoring token in each row.

The first comparison checks how often a discarded branch could help. We follow Qwen to the last accepted node. We keep the subtrees starting with different guesses for the correction. In the next round we check whether the desired token belongs to the candidate set where the tree misses. We then check whether the old subtree reaches the same position. We use the correct token only to measure the opportunity after both trees are complete.

With 15 nodes there were 69 transitions between rounds. The verifier discarded a subtree under the last accepted node in 51. On 42 transitions the next tree missed a token in its candidate set. The earlier subtree reached that position in 21 cases. In two cases it also contained the same preceding token at the required depth. The counts describe when the two filters can apply. Each opportunity still requires a useful prediction.

### Fitting the score adjustment

We train a small model on two prompts and apply it to the third. Each prompt takes a turn as the test case. Each training example starts with the transition scores already available to the drafter. The model uses the top probability, the margin over the second probability, the entropy and the position in the block. It estimates a scale for the scores and the probability that the next token belongs to the candidate list. Training includes the first missing token and stops there.

The model with 21 parameters also attends to the same statistics from discarded draft paths at the corresponding position. It keeps one round of these summaries. The last draft slot has no further score row to contribute. The comparison includes the current scores alone, an indicator of whether old scores are available and a control that reverses the order of old positions. We keep Qwen's discarded hidden states outside this experiment.

| How the search ranks branches | 15 nodes | 31 nodes |
| --- | ---: | ---: |
| Original scores | 72 | 70 |
| Divide by 1.5 | 72 | 67 |
| Divide by 2 | **70** | **66** |
| Fit with current scores | 71 | 67 |
| Add availability of earlier scores | 71 | 67 |
| Add earlier scores in reverse position order | 71 | 68 |
| Add earlier scores at matching positions | 72 | 68 |

The [per-prompt replay](calibration-14371827.csv) shows one additional check for the aligned model at either width compared with using current scores alone. Dividing all scores by two gives competing paths more weight during search. Qwen still makes its ordinary greedy decision. The original search totals match [the earlier best-first search check](best-14372847.csv) on all three answers.

The fixed divisor of two also reduced checks from 179 to 172 in the [earlier restricted search](movements-14372371.csv) with 15 nodes on ten prompts. The three answers above belong to those ten. We treat both results as exploratory. The full comparison fits the coefficients on the original ten and tests each rule on the other twenty prompts. The test uses 15 and 31 nodes for DSpine and for DSpark at depths seven, eleven and fifteen. A GPU timing run must include the model and the search.

On the cluster, use the archived folder from job 14371827 for the first command. The second takes the same four input folders as the earlier adaptive-width comparison.

```bash
python3 -m training.reuse.calibration --pilot "$first_grid"
sbatch training/reuse/calibration.sbatch "$first_grid" "$extra_grid" "$first_depth" "$extra_depth"
```

### How much a fitted ranking changes the number of checks

The [full calibration comparison](calibration-transfer.csv) fits each model on ten mixed prompts. We measure the effect on the other twenty. The preceding pilot used three of the ten fitting prompts. Each entry below counts calls to Qwen with 31 candidates per call. The models in the last three columns fit the same examples. They use current scores alone or also draw on earlier rejected branches. Reversing the order of positions in the discarded branch tests whether matching the positions matters.

| Drafter and maximum depth | Original | Divide by 1.5 | Divide by 2 | Fit current | Reverse history | Align history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSpine, 15 | 310 | 295 | **288** | 292 | 292 | 293 |
| DSpark, 7 | 377 | **370** | 372 | 374 | 371 | 371 |
| DSpark, 11 | 341 | **329** | 330 | 331 | 332 | 332 |
| DSpark, 15 | 338 | **325** | 328 | 327 | 327 | 328 |

For DSpine, the current scores save 18 checks over the original rule. The discarded branches add one check. The best fixed divisor here saves 22 checks. These measurements support keeping the simpler rules in the comparison. We have used the same mixed prompts to make several earlier choices. We treat the results as exploratory.

### How much further a better choice could go

[The bounds](search-limits.csv) cover all 30 mixed answers. The four rules use the original scores, half scores, a fixed penalty of 0.25 per additional token and a penalty that grows with uncertainty. All four use 31 candidate slots in the verifier and the same 16 possible tokens per position. The last two columns give a selector access to the entire answer. It can choose any of the four rules on every call, or choose any advance that the 16 tokens per position permit.

| Drafter and maximum depth | Chain | Original | Half | Fixed | Confidence | Choose any rule | Choose any available path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DSpine, 15 | 570 | 479 | **447** | 457 | 461 | 440 | 342 |
| DSpark, 7 | 667 | 572 | **561** | 567 | 570 | 550 | 503 |
| DSpark, 11 | 606 | 516 | **506** | 507 | 510 | 486 | 417 |
| DSpark, 15 | 597 | 511 | **497** | 503 | 502 | 477 | 399 |

With DSpine, even a perfect choice among these four rules would save at most seven more calls. Picking any available path could save at most 105. Keeping the half-score tree and allowing early stops reaches a lower bound of 439. The first calculation permits arbitrary early stops. The second requires the full advance of the selected rule. The [calculation](../../../training/reuse/README.md#bound-the-benefit-of-choosing-a-path-differently) accounts for the different starting positions after each advance.

We ran the calibration and bound calculations locally with PyTorch 2.9.1 on the archived numeric tables from CPU jobs 14371827, 14371828, 14373438 and 14373439. Both calculations reproduce all 160 shared counts for the original and half-score trees. These counts measure opportunities at fixed answers. The ranking cost still enters complete-request timings.

| Calculation | Revision | SHA-256 of the exported CSV |
| --- | --- | --- |
| Fitted ranking | `e2b0b74` | `5d0f6830f2b31d317bd6a3533bcea1573f41b4b2182cb4543c759f3107efdf6c` |
| Search bounds | `2e61301` | `52c46d66885de86fff0bd1b23c43589a936a2e48cf1dd447f460fc4efb800bde` |

### How much future work a single branch edit saves

The 30 mixed development answers give little support for training a drafter to predict future verification work. On DSpine, the predictor saves 20 calls from the original 479. Dividing each transition score by two before normalization saves 32 calls with the same candidate slots. We therefore repeated the edit experiment under each starting ranking.

The [paired replay](leaf-policies-14455545.csv) covers 3,117 possible starting positions per model and depth. Each answer has a limit of 128 tokens. The table counts verification calls after prompt processing. Each row starts from the half-score tree, which used the fewest calls among the four fixed rankings on these prompts.

| Drafter and maximum depth | Starting tree | Predict acceptance | Predict future savings | Longest available step with hindsight | Fewest calls with hindsight |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSpine, 15 | 447 | 447 | 446 | 427 | 419 |
| DSpark, 7 | 561 | 560 | 560 | 542 | 540 |
| DSpark, 11 | 506 | 499 | 501 | 480 | 473 |
| DSpark, 15 | 497 | 490 | 490 | 472 | 466 |

The predictors learn from 27 prompts and act on the three prompts from the remaining source. Each calculation repeats for all ten sources. The two predictors share an estimate of the probability that Qwen reaches each branch. The future predictor also estimates how many later calls a match saves. Both hindsight calculations use the recorded answer and the same set of permitted edits.

On DSpine, the future predictor made 439 edits. Only 23 changed the distance Qwen advanced at the edited position. Compared with the starting tree, two prompts needed fewer calls, one needed more and 27 tied. The estimated reduction was 0.22%. The descriptive 95% interval runs from a 0.43% increase to a 0.88% reduction. Even if all calls initially took equal time, an average cost increase of 0.224% per call would erase the gain.

The interval uses 10,000 paired draws of whole prompts within each source and keeps fitted predictions fixed. The comparison reuses development prompts and leaves uncertainty about fitting and source selection. The 15-position DSpine result gives no direct estimate for the 31-position GPU implementation. Measure elapsed time with the full search before claiming a speedup.

CPU job `14455545` used revision `6611e81`. The [reproduction commands](../../../training/reuse/README.md#separate-future-work-from-the-choice-of-starting-tree) rebuild the raw table. From the repository root, run the following command to verify both CSV files and regenerate the 80 summaries.

```bash
python3 -B -m training.reuse.leaf_report measurements/results/qwen3-draft-reuse
```

### How the same ranking rules behave on arithmetic

CPU job 14393323 on ins021 replayed the eight complete answers from the L40S development run 14391272. The [counts per answer](math-ranking-14393323.csv) cover 1,911 output tokens. Each column measures calls to Qwen after the prompt. A chain proposes one path. Each tree uses 31 nodes from the same set of 16 candidate tokens at each position. We compare four ways to score the paths.

| Drafter and positions | Chain | Original tree | Half scores | Fixed penalty | Confidence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact, 7 | 653 | 496 | 517 | 498 | 496 |
| DSpark, 11 | 217 | 195 | 196 | 196 | 195 |
| DSpine, 15 | 172 | 146 | 149 | 149 | 146 |
| DSpine, 23 | 144 | 122 | 126 | 130 | 122 |
| DSpine, 31 | 134 | 121 | 123 | 128 | 119 |

The half-score rule saved 32 checks with DSpine at depth 15 on the earlier mixed prompts. On these eight questions, it added three checks with that drafter and 21 with Compact. For Compact it required more checks on seven questions and tied on one. Changing the panel also changes the answer length distribution and the replay conditions. We treat the reversal as a warning against using one ranking rule everywhere.

At depth 31, the confidence penalty saved two checks on question 2 and tied on seven questions. The [paired comparison](math-ranking-14393323-changes.csv) gives a saving of 1.65%. The 95% interval runs from 0.00% to 3.48% across 10,000 bootstrap samples drawn within the four length groups. We use seed 20261212. The number of checks indicates how much work a method can avoid on the recorded answers. Measuring time requires live generation.

The replay uses `e2b0b74`. The exporter verifies every prompt, answer, stop decision and the earlier sequences of advances for the original trees. The count file has SHA-256 `c2378e2a11a1499c3a74922197e07403c24382343e306fa80f477bfcc7147648`. The comparison file has SHA-256 `e9a30e8df13ce47733bf80f0619cd176272f7e21b44973e4b048fed3c372817c`.

### What ranking changes on 64 mixed conversations

Jobs 14393324 on ins003 and 14393325 on ins024 replayed 8,061 output tokens. The [counts by conversation](mixed-ranking-14393324-14393325.csv) measure Qwen calls after processing the prompt. Only three conversations reached an end token. The other 61 reached the limit of 128 tokens.

| Drafter and positions | Chain | Original tree | Half scores | Fixed penalty | Confidence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact, 7 | 3,886 | 2,900 | 2,986 | 2,892 | 2,890 |
| DSpark, 11 | 1,412 | 1,201 | 1,216 | 1,182 | 1,182 |
| DSpine, 15 | 1,303 | 1,064 | 1,044 | 1,054 | 1,052 |
| DSpine, 23 | 1,251 | 1,026 | 1,011 | 1,039 | 1,008 |
| DSpine, 31 | 1,239 | 1,020 | 1,002 | 1,032 | 1,000 |

The confidence penalty saved 20 calls for DSpine at depth 31. Eighteen conversations improved, five required more calls and 41 tied. The saving was 1.96% with a paired 95% interval from 0.84% to 2.99%. Compact saved ten calls with that penalty. The interval ranges from a 0.14% loss to a 0.84% gain. Halving scores cost Compact 86 checks. The ranking rule matters less than the choice between a chain and a tree in this experiment.

The strict comparison to jobs 14392263 and 14392264 detected [one difference](mixed-ranking-reference.csv) among 320 shared trajectories. All output tokens matched. On conversation 21, the original DSpark tree needed 34 calls in the earlier replay and 35 in the later one. At call 25, the two paths advanced four tokens and three tokens. Another one-token step brought the second path to the same position. Job 14393664 on ins003 tested [six cache schedules](dspark-schedules-14393664.csv) at that position. Each advanced four tokens. All six produced identical cached states, candidate scores, token IDs and trees. The original cause remains unknown.

The [paired changes](mixed-ranking-14393324-14393325-changes.csv) compare rules within the same ranking jobs. DSpark's confidence penalty saved 19 of 1,201 calls, or 1.58%. Removing conversation 21 from both methods changed the saving to 17 of 1,166 calls, or 1.46%. The analysis checks all four receipts and the exact failed replication. We use 10,000 resamples of whole conversations with seed 20261213. These comparisons are exploratory. Speed and GPU cost require a separate live test.

### Score both DSpark searches on the same proposals

Jobs 14393680 on ins003 and 14393682 on ins078 regenerated the same 8,061 Qwen tokens across 64 conversations. The first token of each answer comes from the prompt pass. We computed one DSpark proposal at each of the remaining 7,997 possible starting points. Both searches recovered the same original tree at every position. Each rule then took its own sequence of steps through the answer.

| Method | Qwen calls after prefill |
| --- | ---: |
| DSpark chain | 1,412 |
| Original tree | 1,200 |
| Copy at the last confirmed token | 1,206 |
| Copy at four selected branches | 1,202 |
| Continue paths at the last position | 1,192 |
| Halve ranking scores | 1,217 |
| Fixed penalty | 1,182 |
| Confidence penalty | 1,182 |

The [paired changes](dspark-all-starts-14393680-14393682-changes.csv) compare each method with the chain and original tree. The confidence penalty saved 18 calls relative to the original tree. It helped on 17 conversations and hurt on three. The 1.50% saving has a paired 95% interval of 0.70% to 2.32%. We resampled whole conversations with replacement 10,000 times using seed 20261213. The fixed penalty reached the same total with 15 improvements and four losses.

The [individual records](dspark-all-starts-14393680-14393682.csv) compare every advance with earlier CPU experiments. All 256 paths from jobs 14392263 and 14392264 matched. Of the 320 paths from jobs 14393324 and 14393325, 317 matched. Conversation 21 took 34 calls with the original tree, reproducing the earlier lookup run. On conversation 61, halving scores took 24 calls against the earlier 23. The fixed penalty changed two advances from nine and one to eight and two. Both versions took 23 calls. Removing both conversations leaves 1,143 calls for the original tree and 1,127 for the confidence penalty. The saving becomes 1.40%.

A scheduler that knows the complete answers could select the best of seven tree policies once per conversation. It would need 1,155 calls. Choosing at every call with knowledge of the future lowers this bound to 1,130. Restricting the choice to the four ranking methods gives 1,142. The calculation takes each chosen step in full. It uses the future answer to minimize the remaining steps at each position. These figures bound the number of calls on this replay. Live GPU measurements must also include proposal and selection time.

### How much verification work two active requests can share

Suppose one answer requires nine checks and another requires fourteen. Both start in the same round. The first slot becomes available after nine checks. Waiting for the pair to finish leaves it empty for five rounds. A queue can admit the next request immediately. Each active request keeps one slot with 31 candidate positions and one confirmed token.

The [schedule comparison](two-slot-schedules.csv) uses the recorded [arithmetic](math-depth-routes-14392481.csv) and [mixed](mixed-depth-routes-14392482-14392483.csv) paths. Each entry counts calls to the verifier after prefill. All requests arrive at time zero. The projection assumes that each request keeps its original sequence of advances under either schedule.

| Prompts and DSpine depth | Fixed pairs | Best pairing | Best fixed split | Refill in order | Refill in reverse | Best assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic, 15 | 82 | 77 | 82 | 78 | 78 | 74 |
| Arithmetic, 23 | 72 | 66 | 70 | 66 | 66 | 61 |
| Arithmetic, 31 | 72 | 65 | 71 | 65 | 64 | 61 |
| Mixed, 15 | 303 | 247 | 291 | 240 | 246 | 240 |
| Mixed, 23 | 298 | 241 | 289 | 234 | 241 | 233 |
| Mixed, 31 | 296 | 239 | 286 | 232 | 239 | 231 |

The best pairing assumes the scheduler knows the number of checks for every answer in advance. Sort the answers by that count and pair neighbors. Each pair costs as much as the longer answer. The longest answer sets one cost regardless of its partner. Pairing it with the second longest removes both from the remaining work. Repeating this argument gives the minimum total.

The best fixed split tests three allocations for each original pair. The two requests receive 15 and 47 candidates, 31 and 31, or 47 and 15. We record the fewest calls. Each request keeps its width until completion. The best assignment computes the shortest possible schedule at width 31 by dividing the known work between two slots. Both calculations use future information. Refilling in order only needs to know which slots have finished.

On 30 mixed answers at depth 31, the original paths require 461 individual checks. Immediate admission shares 229 calls across both slots and uses three more for a single request. The fixed pairs require 296 calls. Refilling in input order saves 21.62% of calls against these pairs. The best pairing with advance knowledge needs 239 calls, so the saving falls to 2.93% against that comparison. Reversing the queue gives 239 calls for immediate admission. The best possible assignment to slots takes 231. All five counts describe a fixed replay. Prefill, scheduling work, changes in output and the cost per call all affect wall time. The CPU replays use the original recorded answers. The later L40 run produced different arithmetic answers.

```bash
python3 -m training.reuse.admission measurements/results/qwen3-draft-reuse
```

#### How the input order changes the comparison

We hold the questions and the recorded advances fixed. For each order, we compute the percentage of fixed-pair calls that refill saves. The [order comparison](two-slot-orders.csv) enumerates all 40,320 orders of the eight arithmetic questions. For the 30 mixed prompts it draws 100,000 uniform permutations with seed 20261213. All depths use the same orders within a panel. The endpoints below are the 2.5th and 97.5th percentiles across orders. They describe variation in this queue. Generalization to other prompts requires separate data.

| Prompts and DSpine depth | Mean saving | Lower percentile | Upper percentile | Ties |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic, 15 | 6.33% | 0.00% | 13.79% | 2,936 |
| Arithmetic, 23 | 8.37% | 0.00% | 16.22% | 1,376 |
| Arithmetic, 31 | 8.36% | 0.00% | 16.44% | 1,760 |
| Mixed, 15 | 23.95% | 17.06% | 29.41% | 0 |
| Mixed, 23 | 24.99% | 17.83% | 30.65% | 0 |
| Mixed, 31 | 25.01% | 17.83% | 30.63% | 0 |

For mixed prompts at depth 31, 84,270 orders reach or exceed the original 21.62% saving. Each distinct pair has probability 1/29 of appearing together. Adding the larger count in every possible pair and dividing by 29 gives 315.276 expected calls. The sampled pair mean is 315.267. For refill, keep the difference between slot finish times. A new request with $x$ checks changes the gap from $d$ to $|d-x|$ because the earlier slot takes that request. Half the sum of total checks and the final gap gives the completion count. The mean across the sampled orders is 236.008 calls. The mean percentage uses each order’s own denominator.

```bash
python3 -m training.reuse.admission_order measurements/results/qwen3-draft-reuse
```

### Starting the next prompt as soon as a slot opens

Job 14393625 on ins008 generated answers on CPU for the eight arithmetic questions with a limit of 512 tokens. Ordinary Qwen in Transformers and 14 controlled conditions produced [120 grades](cpu-answers-14393625.csv). Every response ended and gave the correct number. The 120 responses contain 23 distinct token sequences across the eight questions. Each policy produced identical answers under the two admission schedules. At depth 31, three of the eight answers matched ordinary Transformers token for token. The [queue totals](cpu-admission-14393625.csv) count each joint call once.

| Method | Qwen calls with fixed pairs | Qwen calls with immediate admission |
| --- | ---: | ---: |
| Serial Qwen per request | 1,078 | 1,043 |
| Released DSpine chain | 99 | 93 |
| Tree at depth 15 | 82 | 78 |
| Tree at depth 23 | 72 | 66 |
| Tree at depth 31 | 71 | 65 |
| Build 63 candidates and keep 31 | 71 | 65 |
| Keep all 63 when one request remains active | 70 | 64 |

The three depth comparisons use 31 candidates. At depth 31, the two schedules each verified 122 drafts. Immediate admission raised the number of shared calls from 51 to 57. Four answers finished earlier in verification calls and four finished at the same call. Prompt processing and draft time still count toward each response time on a GPU.

To isolate the benefit of spare rows, the last two methods compute the same ranking of 63 candidates at each common prefix. With immediate admission, the eighth answer had 210 confirmed tokens when the seventh ended. Retaining 31 candidates required eight more calls with 32 rows each. Using all 63 required seven with 64 rows each. The eighth answer ended at 324 tokens either way. Over the whole queue this change saved one call and increased the rows from 3,904 to 4,096. Saving one of eight steps allows each wider step to take up to 14.29% longer on average before the gain disappears. Each step includes drafting and verification.

### How many requests can share 64 verification rows

At depth 31, two requests can each use 31 candidate rows and one confirmed token. Four requests can each use 15 candidates and one confirmed token. We estimate the number of calls under each schedule using the [recorded paths](verification-rows.csv) from jobs 14392481 through 14392483. Every request arrives at time zero. Each free slot takes the next waiting request in input order. Every active request keeps its candidate count through completion.

| Panel | Active requests | Candidates per request | Qwen calls | Draft passes | Total rows sent to Qwen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 1 | 63 | 110 | 110 | 7,040 |
| Arithmetic | 2 | 31 | 65 | 121 | 3,872 |
| Arithmetic | 4 | 15 | 53 | 163 | 2,608 |
| Mixed | 1 | 63 | 431 | 431 | 27,584 |
| Mixed | 2 | 31 | 232 | 461 | 14,752 |
| Mixed | 4 | 15 | 135 | 524 | 8,384 |

The four-request schedule saves 97 Qwen calls on mixed answers and adds 63 calls to DSpine. On arithmetic it saves 12 Qwen calls and adds 42 drafts. Suppose each Qwen call costs the same and each draft costs the same. For the eight arithmetic answers, the additional drafting time consumes the savings when one draft takes 12/42 of the time of a Qwen call. In practice, verification cost also depends on active rows, attention, context length and launch overhead.

Across all 40,320 arithmetic orders, four slots save 23.16% of calls on average relative to two. Across 100,000 sampled mixed orders, the corresponding saving is 39.78%. The same order enters both sides of each comparison. These figures hold the generated answers fixed. A live test must include the cost of drafting, processing prompts and returning each answer.

From the repository root, reproduce the calculations with the following command.

```bash
python3 -m training.reuse.concurrency measurements/results/qwen3-draft-reuse
```

## How far does the published training configuration transfer?

We ran the [authors' optimizer](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/utils/optim.py) on a small BF16 tensor with a constant gradient. We recorded the learning rate before every update. We also restored the halfway checkpoint in a second optimizer. The remaining learning rates, BF16 weights and FP32 master weights agreed exactly in each [schedule](optimizer-schedule.csv).

The two-pass H100 experiment used 72 updates. The first three rates from the pinned code are 0.000300, 0.000600 and 0.000600302. The transition into cosine decay overshoots the nominal peak by 0.05%. The larger difference comes from warmup. Ten passes on our data give 360 updates and 14 warmup steps. Exactly 1.3 million examples would give 25,390 updates and 1,015 warmup steps at the same batch size. The last row illustrates the effect of scale using a rounded dataset count. The calculation cannot explain the loss curve by itself.

The [Qwen3-8B training configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_8b.py) sets the input limit at 4,096. We split our [validation windows](length-limit.csv) using the zero-based index of the preceding token and the count of recorded labels. Ten selection windows and twelve additional windows start beyond the limit. Every other window fits in full. This sensitivity check keeps the existing tokenization. The authors' parser can encode multiple answers from one conversation together.

On the 244 additional windows within the limit, DSpark matched 1,050 tokens. The compact model matched 251 at update 1,024 and 271 at update 1,536. The final compact checkpoint matched 293 on all 256 windows. Even granting it all 293 within the limit leaves a gap of at least 757. The split uses jobs 14371435 and 14371945. The final count comes from the [fixed-update comparison](prefix-decay.csv).

```bash
python3 -m training.reuse.recipe_audit --deepspec "$root/sources/deepspec"
python3 -m training.reuse.recipe_audit --panel "$panel" "$earlier_replay"
```

## How grouping proposals changes the cost of verification

In the [earlier A6000 comparison](packet-totals-14456963.csv), each of 24 GSM8K development questions ran twice. At one request Golem used 0.710 GPU seconds per correct answer and native DSpine used 0.983. At four simultaneous requests those costs were 0.521 and 0.449 respectively. Both methods got 44 of 48 responses correct at that load. Only 16 of the 48 native responses matched the controlled responses token for token. The native comparison measures serving performance with different generated outputs.

The [new A6000 pilot](golem-cross-totals-14876364.csv) isolates two changes to Golem. The first combines dense calculations across active draft requests. The second changes the order of the GPU programs that verify those drafts. Each method generated the same 1,760 tokens as serial Qwen over two passes of one group of four different development questions. The pilot uses a different card and separate questions from the earlier comparison.

| Method | Tokens per second | GPU seconds per 1,000 tokens | GPU seconds per correct answer |
| --- | ---: | ---: | ---: |
| Serial Qwen at four requests | 145.15 | 6.889 | 1.516 |
| Golem | 658.00 | 1.520 | 0.334 |
| Golem with grouped drafts | 780.01 | 1.282 | 0.282 |
| Golem with interleaved verification | 747.81 | 1.337 | 0.294 |
| Golem with both changes | **900.58** | **1.110** | **0.244** |

The [paired measurements](golem-cross-comparisons-14876364.csv) give a 26.94% reduction in time for both changes together. The [interaction calculation](golem-cross-interaction-14876364.csv) subtracts the two separate savings from the combined saving. Per group the changes saved 209.20 ms and 160.60 ms separately and 360.23 ms together. The combined saving falls 9.57 ms short of their sum. With one group we cannot estimate variation across groups. This pilot has no native engine comparison.

The earlier run used commit `e29d1d5566d5aa44027c6a03a63b8f026479e8d9`. The pilot used commit `64b7cf78f65b97deb341d84480689ad9acbdf08f`. The aggregate CSV files match the SHA-256 digests in the two completion records. The private records retain the original tokens, timings and replay evidence.

## What changes when a request finishes early

We compared the same 24 GSM8K development questions under two arrival rules. In the [fixed groups](golem-fixed-totals-14871211.csv), the next group waits for all four requests to finish. In the [continuous queue](golem-queue-totals-14875070.csv), Golem admits the next request whenever a slot opens. SGLang receives the entire list and controls its own scheduling. The two studies used different physical A6000 cards. Each row includes the time to process the prompt and return the last token. Each study used two passes over the same questions.

| Arrival rule | Method | Tokens per second | GPU seconds per 1,000 tokens | GPU seconds per correct answer |
| --- | --- | ---: | ---: | ---: |
| Fixed groups of four | Controlled Qwen | 112.40 | 8.896 | 3.066 |
| Fixed groups of four | Native Qwen | 108.07 | 9.253 | 3.243 |
| Fixed groups of four | Golem | 657.05 | 1.522 | 0.524 |
| Fixed groups of four | Golem with grouped drafts | 747.14 | 1.338 | 0.461 |
| Fixed groups of four | Native DSpine | **755.02** | **1.324** | **0.453** |
| Continuous queue | Serial Qwen | 152.78 | 6.545 | 2.255 |
| Continuous queue | Native Qwen | 153.79 | 6.502 | 2.253 |
| Continuous queue | Golem | 731.98 | 1.366 | 0.471 |
| Continuous queue | Golem with grouped drafts | 888.18 | 1.126 | 0.388 |
| Continuous queue | Native DSpine | **992.87** | **1.007** | **0.348** |

All rows scored 44 of 48 responses correctly. Both Golem variants matched all 48 serial Qwen responses exactly in each study. Native DSpine matched 16 of the 48 serial Qwen responses in fixed groups and 13 of 48 in the queue. It matched 14 and 15 of its own native Qwen responses respectively. This distinction matters because changing the generated tokens changes the amount of work. Native DSpine also produced distinct responses between passes for eight of 24 questions in the queue.

### How grouping helps

In [fixed groups](golem-fixed-comparisons-14871211.csv), grouping saved 12.06% of GPU time per correct answer against Golem. A 95% interval from 10,000 paired resamples of six complete groups spans 9.91% to 14.89%. In the separate instrumented replay, each proposal with all four requests active took 13.15 ms on average after grouping and 29.92 ms before. The number of verification calls rose from 400 to 402 over the two passes. The generated proposals changed on all 24 questions. The accepted lengths changed on nine. Grouping reduced the cost of each set of proposals while preserving every final answer token.

Against native DSpine, grouped Golem took 1.85% more GPU time per correct answer in fixed groups. The paired interval spans a 17.71% loss to a 9.81% saving. At one request, grouped Golem took 0.715 GPU seconds per correct answer and native DSpine took 0.990. Each method gave 44 correct responses at that load. Native Qwen produced 46 correct responses there.

In the [queue comparison](golem-queue-comparisons-14875070.csv), grouping saved 18.01% in one order and 17.18% in reverse order. Pooling total time and correct answers gives a 17.59% saving. Grouped Golem used 11.60% more time per correct answer than native DSpine. To draw level on time at equal grades, Golem needs to save 1.774 of its 17.071 seconds. With 268 calls, the required average saving is 6.62 ms per call. Both passes reuse one set of requests. They give us two observations of the same workload, so we report each order separately.

Job `14871211` used commit `3b8712b1b9f3f1af1fa1de7f01ed988d3f642853`. Job `14875070` used commit `39f7d3b6165fa8b2c5be69d945f9eee11045f2b8`. Each aggregate file matches its completion record. Both runs use target revision `b968826d9c46dd6066d109eabc6255188de91218`.

## Which changes reduce the cost of a correct answer?

The [six comparisons](golem-ablations-24.csv) measure each change against its own baseline on the same card. Each study runs the same six groups of four development questions twice. A positive saving means the new method took less GPU time per correct answer. Each interval keeps both passes of each group together. Across the studies, we varied both the GPU and the driver.

| Change | GPU | Tokens per second | GPU seconds per correct answer | Saving with paired 95% interval |
| --- | --- | ---: | ---: | ---: |
| Interleave pairs of verification tiles | A6000 | 665.41 to **732.35** | 0.518 to **0.471** | 9.14% [7.58%, 11.10%] |
| Combine verification attention across requests | A6000 | 667.01 to **671.65** | 0.517 to **0.513** | 0.69% [0.58%, 0.86%] |
| Use one 128-row tile for large projections | A6000 | 664.11 to **742.06** | 0.519 to **0.464** | 10.50% [8.78%, 12.72%] |
| Use one 128-row tile for large projections | L40S | 759.24 to **784.79** | 0.442 to **0.428** | 3.26% [2.72%, 4.06%] |
| Restrict draft scoring to 32,768 tokens | A6000 | **667.25** to 655.80 | **0.516** to 0.525 | −1.75% [−9.63%, 3.89%] |
| Group vocabulary projection in Compact at step 4,608 | A6000 | 215.44 to **227.70** | 1.599 to **1.513** | 5.38% [4.50%, 6.53%] |

The larger tiles save more time when three or four requests remain active. With four requests, the A6000 required 49.53 ms for the original verification and 36.19 ms with a single wide tile. The L40S required 32.33 and 28.50 ms. These measurements hold the first proposal trees fixed. The table includes all later calls, including calls with fewer active requests.

The restricted draft vocabulary lowered the number of scores computed from 4.31 billion to 1.01 billion. It changed the proposals on 19 of 24 questions. Golem needed 432 verification calls compared with 400 for the complete vocabulary. We retained the complete vocabulary for the joint experiments. The Compact change reduced the number of output projections from 3,800 to 1,552. Both versions produced identical proposals, accepted lengths and final tokens.

### Why each device needs a separate Qwen reference

Jobs `14871689`, `14874375` and `14876926` produced identical references on A6000s. The L40S job `14876262` used the same code as `14876926`, the same prompts, target revision, CUDA runtime and Torch version. Only eight of 24 answers matched across the two setups. One grade changed. Each A6000 reference produced 7,581 tokens with 22 correct answers. The L40S produced 7,724 tokens with 23 correct. Both variants within each comparison preserved every reference token. The two setups use different GPU models and driver versions, so the cross-device comparison cannot isolate either cause.

### How proposal depth limits the number of rounds

Compact at step 4,608 accepted 2.99 draft tokens per active request step across fixed groups. Grouped Golem accepted 15.55. Both use 31 proposed nodes. Compact can extend a path through seven consecutive positions. Grouped Golem can extend a path through 31 positions. More alternatives at a given position can improve the chance of acceptance while leaving the maximum path length unchanged.

For an answer of length $L$, the initial prompt computation supplies the first token. A verifier can then accept at most $d$ proposals and supply one additional target token in each round. Even a perfect drafter needs at least $\lceil (L-1)/(d+1)\rceil$ visits. For example, a 238-token answer needs 30 visits at depth seven or 15 visits at depth 15.

In fixed groups, each group needs at least the largest count of its four members. For a queue with immediate refill, we assign each next request to the first available slot. Increasing a service time increases or preserves every sorted slot availability time. Applying that observation at every admission proves that perfect service lengths give a lower bound for each order. An unrestricted ordering also needs at least the largest individual count and the sum of all counts divided by four, rounded up.

The [depth calculation](golem-depth-bounds.csv) uses identical prompt and answer tokens from the controlled portions of five runs. Each row covers one pass. The fixed groups were identical in both passes. The queue used opposite orders.

| Draft depth | Minimum individual visits | Minimum fixed group rounds | Minimum queue rounds in forward order | Minimum queue rounds in reverse order |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 957 | 355 | 255 | 259 |
| 15 | 484 | 179 | 129 | 131 |
| 23 | 324 | 119 | 87 | 88 |
| 31 | 247 | 92 | 66 | 67 |

Grouped Golem took 201 rounds in fixed groups and 125 and 143 in the queue. For equal decoding time after prefill, even a perfect seven-position path needs an average round time at most 201/355 of Golem’s in fixed groups. Compact therefore needs at least a 43.38% reduction in average time per round. The bound concerns rounds. Latency depends on the proposal, verification and scheduling costs of each round. The earlier [extension experiment](compact-depth-14455883.csv) kept the first seven predictions fixed and granted free correct continuations. The calculation here allows even the first seven predictions to become perfect.

The [cost exporter](../../../training/reuse/golem_ablation.py) checks the recorded totals and paired intervals. The [depth calculation](../../../training/reuse/golem_depth_bound.py) verifies each timing file, compares all input and output tokens and exports aggregate counts. CPU job `14877659` used the controlled evidence from `14876149`, `14871211`, `14875070`, `14871689` and `14876926`. CPU job `14877728` reproduced the paired cost table.
