# Transformer LM resource accounting

Deliverable: `transformer_accounting` (handout section 3, "Resource accounting").
Everything here is computed by formula from the architecture in `model/modules.py`; nothing was measured.

## Setup

Notation: `V` = vocab_size, `T` = sequence length, `L` = num_layers, `d` = d_model, `h` = num_heads, `d_k = d/h`.

- Multiplying an `m×n` by an `n×p` matrix costs `2mnp` FLOPs.
- FLOPs are for **one sequence** (batch size 1) of `T = context_length` tokens, forward pass only.
- Only matrix multiplies are counted. RMSNorm, softmax, SiLU, RoPE, residual adds and the embedding lookup are ignored.
- The causal mask does not reduce the count, because the full `T×T` score matrix is computed and then masked.

| model | L | d | h | d_ff |
|---|---|---|---|---|
| small | 12 | 768 | 12 | 2,048 |
| medium | 24 | 1,024 | 16 | 2,752 |
| large | 36 | 1,280 | 20 | 3,392 |
| XL | 48 | 1,600 | 25 | 4,288 |

All use `V = 50,257` and `T = 1,024`. The handout gives `d_ff` only for XL; the others follow the same rule (nearest multiple of 64 to 8d/3).

## Writeup answers

**(a)** The model has **1,640,452,800** trainable parameters (about 1.64 billion). At 4 bytes each, loading it takes **6.56 GB** (6.11 GiB).

**(b)** The matrix multiplies are the Q, K, V and output projections, `QKᵀ`, attention × `V`, and the three SwiGLU multiplies in each of the 48 blocks, plus the final LM head (listed below). Together they require **3,516,769,894,400 FLOPs ≈ 3.52 TFLOPs**.

**(c)** The feed-forward networks require the most, at **57.5%** of the total, followed by attention at 37.8% (mostly its four projections, 28.6%). The LM head is only 4.7%.

**(d)** As the model grows, the feed-forward share rises (39.8% → 57.5%) and the LM head share falls (27.1% → 4.7%), because per-block projections and FFN scale as `L·d²` while the LM head scales only as `d`. Attention as a whole rises slightly (33.1% → 37.8%): its projections gain share, while its `T²` multiplies, which scale as `L·d`, lose share (13.3% → 9.2%). The full breakdown is below.

**(e)** With `T = 16,384` (16×), one forward pass takes **133.6 TFLOPs, 38.0× more**, because `QKᵀ` and attention × `V` grow as `T²` (256×) while everything else grows 16×. Those two multiplies go from 9.2% to **61.7%** of the total, so attention now dominates (73.8%), while the FFN drops to 24.2% and the LM head to 2.0%.

## Details

### (a) Parameters of GPT-2 XL

| component | formula | parameters |
|---|---|---|
| Token embedding | `V·d` | 80,411,200 |
| Attention, per block | `4d²` | 10,240,000 |
| SwiGLU, per block | `3·d·d_ff` | 20,582,400 |
| 2 RMSNorms, per block | `2d` | 3,200 |
| *One block* | | *30,825,600* |
| All 48 blocks | | 1,479,628,800 |
| Final RMSNorm | `d` | 1,600 |
| LM head | `V·d` | 80,411,200 |
| **Total** | | **1,640,452,800** |

The linear layers have no biases, the LM head is not tied to the embedding, and RoPE has no trainable parameters.

### (b) Matrix multiplies of GPT-2 XL

| matrix multiply | shapes | FLOPs per block | all 48 blocks |
|---|---|---|---|
| Q, K, V projections | 3 × `(d×d)(d×T)` | `6Td²` = 15,728,640,000 | 754,974,720,000 |
| Attention scores `QKᵀ` | h × `(T×d_k)(d_k×T)` | `2T²d` = 3,355,443,200 | 161,061,273,600 |
| Attention × `V` | h × `(T×T)(T×d_k)` | `2T²d` = 3,355,443,200 | 161,061,273,600 |
| Output projection | `(d×d)(d×T)` | `2Td²` = 5,242,880,000 | 251,658,240,000 |
| SwiGLU `W1`, `W3` | 2 × `(d_ff×d)(d×T)` | `4T·d·d_ff` = 28,101,836,800 | 1,348,888,166,400 |
| SwiGLU `W2` | `(d×d_ff)(d_ff×T)` | `2T·d·d_ff` = 14,050,918,400 | 674,444,083,200 |
| LM head (once) | `(V×d)(d×T)` | – | `2TdV` = 164,682,137,600 |
| **Total** | | | **3,516,769,894,400** |

Overall: `L·(8Td² + 4T²d + 6T·d·d_ff) + 2TdV`. The number of heads cancels out.

### (d) Breakdown by model size

GFLOPs, with the share of the total in parentheses:

| component | small | medium | large | XL |
|---|---|---|---|---|
| Attention: Q, K, V, output projections | 58.0 (19.9%) | 206.2 (24.8%) | 483.2 (27.3%) | 1,006.6 (28.6%) |
| Attention: `QKᵀ` and attention × `V` | 38.7 (13.3%) | 103.1 (12.4%) | 193.3 (10.9%) | 322.1 (9.2%) |
| *Attention, total* | *96.6 (33.1%)* | *309.2 (37.2%)* | *676.5 (38.2%)* | *1,328.8 (37.8%)* |
| Feed-forward (SwiGLU) | 116.0 (39.8%) | 415.5 (50.1%) | 960.3 (54.3%) | 2,023.3 (57.5%) |
| LM head | 79.0 (27.1%) | 105.4 (12.7%) | 131.7 (7.4%) | 164.7 (4.7%) |
| **Total** | **291.6** | **830.2** | **1,768.5** | **3,516.8** |

For large, 8d/3 = 3,413.3, whose nearest multiple of 64 is 3,392. The default in `SwiGLU` rounds *up* instead, giving 3,456, which would raise the large total by 1% to 1,786.7 GFLOPs (FFN share 54.8%). The other three sizes are the same either way.

### (e) GPT-2 XL at T = 16,384

| component | T = 1,024 | T = 16,384 | growth |
|---|---|---|---|
| Attention: Q, K, V, output projections | 1.007 T (28.6%) | 16.106 T (12.1%) | 16× |
| Attention: `QKᵀ` and attention × `V` | 0.322 T (9.2%) | 82.463 T (61.7%) | 256× |
| *Attention, total* | *1.329 T (37.8%)* | *98.569 T (73.8%)* | *74.2×* |
| Feed-forward (SwiGLU) | 2.023 T (57.5%) | 32.373 T (24.2%) | 16× |
| LM head | 0.165 T (4.7%) | 2.635 T (2.0%) | 16× |
| **Total** | **3.517 T** | **133.578 T** | **38.0×** |

The parameter count does not change, since RoPE adds no learned position embeddings.
