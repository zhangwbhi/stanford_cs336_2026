# AdamW resource accounting

Deliverable: `adamw_accounting` (handout section 4.3). Everything is float32 (4 bytes per value).

Notation: `B` = batch_size, `T` = context_length, `L` = num_layers, `d` = d_model, `h` = num_heads, `V` = vocab_size, with `d_ff = 8d/3`.

## (a) Peak memory

| part | count | bytes |
|---|---|---|
| Parameters | `P = 2Vd + d + L(12d² + 2d)` | `4P` |
| Gradients | one per parameter | `4P` |
| Optimizer state | `m` and `v` per parameter | `8P` |
| Activations | `A = L(56/3·BTd + 2BhT²) + BTd + 2BTV` | `4A` |
| **Total** | | **`16P + 4A`** |

The activations in one block are:
- 2 RMSNorm outputs: `2BTd`
- Q, K and V: `3BTd`
- `QKᵀ` and softmax: `2BhT²`
- Weighted sum and output projection: `2BTd`
- W1, W3, SiLU and the element-wise product: `4BT·d_ff = 32/3·BTd`
- W2: `BTd`

Outside the blocks: the final RMSNorm (`BTd`), the logits (`BTV`) and the cross-entropy softmax (`BTV`).

## (b) GPT-2 XL

`P = 1,635,537,600` with `d_ff = 8d/3` (1,640,452,800 with the real `d_ff = 4,288`).

**Memory ≈ 16.36 GB · batch_size + 26.17 GB** (16,356,614,144 · B + 26,168,601,600 bytes).

Fitting in 80 GB means `B ≤ 3.29`, so the **maximum batch size is 3**. Reading 80 GB as 80 GiB gives 3.65, so still 3.

## (c) FLOPs for one AdamW step

About **14P FLOPs** per step, since each parameter needs a fixed number of element-wise operations:

| operation | FLOPs per parameter |
|---|---|
| `m` update | 3 |
| `v` update | 4 |
| Weight decay | 2 |
| `α_t · m / (√v + ε)` and subtract | 5 |

`α_t` is computed once per step, so it is negligible. For GPT-2 XL this is about 2.3 × 10¹⁰ FLOPs, which is tiny next to the forward and backward passes.

## (d) Training time for GPT-2 XL on one H100

- One step costs 3 × forward pass × batch size. The backward pass is 2× the forward pass, and the forward pass is 3.517 × 10¹² FLOPs per sequence (`transformer_accounting` (b)).
- Total: 3 × 3.517 × 10¹² × 1,024 × 400,000 ≈ **4.32 × 10²¹ FLOPs**.
- Throughput at 50% MFU: 0.5 × 495 TFLOP/s = 2.475 × 10¹⁴ FLOP/s.
- Time: 4.32 × 10²¹ / 2.475 × 10¹⁴ ≈ 1.75 × 10⁷ s ≈ **4,850 hours (about 202 days)**.
