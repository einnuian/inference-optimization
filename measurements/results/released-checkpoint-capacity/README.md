# Stored parameter counts for the five released Qwen3-8B drafters

Both DFlash releases store 1,048,626,432 BF16 values across the same 58 core tensors. The DeepSpec checkpoint also stores the input embedding and language-model output matrix. Those two matrices add 1,244,659,712 values to its published checkpoint.

| Released checkpoint | All stored BF16 values | Input embedding and output matrix | Remaining BF16 values |
|---|---:|---:|---:|
| DeepSpec EAGLE-3 | 1,546,666,240 | 1,244,659,712 | 302,006,528 |
| Red Hat P-EAGLE | 2,091,962,368 | 1,244,659,712 | 847,302,656 |
| Author DFlash | 1,048,626,432 | 0 | 1,048,626,432 |
| DeepSpec DFlash | 2,293,286,144 | 1,244,659,712 | 1,048,626,432 |
| DeepSpec DSpark | 2,371,081,729 | 1,244,659,712 | 1,126,422,017 |

The third column counts tensors named `embed_tokens.weight` and `lm_head.weight`. Each has shape 151,936 × 4,096. P-EAGLE sets `embed_requires_grad` to true, so its training configuration includes the 622,329,856-value input embedding among its trainable weights. Runtime memory also depends on how each loader shares weights with the target.

Both DFlash configs specify five full-attention layers, 32 query heads, eight key/value heads and target feature taps at layers 1, 9, 17, 25 and 33. The checkpoint names and shapes match for every core tensor. At least one sampled byte differs in each of the 58 pairs, proving that each pair contains different weights. Author DFlash registers an anchor plus 15 proposals and uses Transformers 4.57.3. DeepSpec DFlash registers seven proposals and uses Transformers 5.10.2. The seven-proposal development comparisons retain the training and runtime differences.

DSpark adds 77,795,585 values to the DeepSpec DFlash core. Its two 151,936 × 256 Markov matrices account for 77,791,232 values. Its confidence projection and bias account for the remaining 4,353.

The audit reads the verified acquisition receipts, hashes the model configurations, counts tensor shapes, and samples up to 64 bytes at the beginning, middle and end of each tensor. The result records the published model revisions, registered whole-file weight digests, newly observed header digests and sparse byte fingerprints. Matching sparse fingerprints establish agreement at the sampled locations. [Raw checkpoint measurements](released_capacity.json)

From the project checkout, reproduce the measurements against the training root containing `released-checkpoints/`.

```sh
python3 tools/inspect_released_capacity.py "$HPML_TRAIN_ROOT"
```
