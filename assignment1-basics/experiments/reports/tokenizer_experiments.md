# Tokenizer experiments

Deliverable: `tokenizer_experiments` (handout section 2.7).
Raw run outputs (ignored by git) are under `experiments/outputs/autodl_tok_exp/`:
`tokenizer_experiments/20261231-051122/` (all four parts, generated `report.md`) and
`bpe_tinystories/latest/` (the TinyStories tokenizer trained on the container).

## Setup

| | |
|---|---|
| Machine | autoDL container, 16 vCPU quota, 62 GiB limit |
| Code | `0d4b20c` (`tokenizer/tokenizer.py`, `experiments/tokenizer_experiment.py`) |
| TinyStories tokenizer | vocab 10,000, trained on the container in 25.5 s. Its vocab and all 9,743 merges are identical to the local run in `bpe_owt.md`. |
| OpenWebText tokenizer | vocab 32,000, `bpe_owt/20261229-053926` (the run in `bpe_owt.md`) |
| Documents for (a), (b) | sampled with seed 0 from the **validation** files, which neither tokenizer was trained on |
| Compression ratio | UTF-8 bytes / tokens, summed over the sampled documents, without the `<\|endoftext\|>` separators |

Run with `bash experiments/run_tokenizer_experiments.sh all`. The whole run took 9.6 min: analysis 1 min, encoding 8.6 min.

## Writeup answers

**(a)** On 10 sampled documents, the TinyStories tokenizer (10K) compresses TinyStories to **4.14 bytes/token** and the OpenWebText tokenizer (32K) compresses OpenWebText to **4.31 bytes/token**.

**(b)** With the TinyStories tokenizer, the same OpenWebText documents compress to only **3.31 bytes/token** (30% more tokens; 38% more on a 1,000-document sample). The children's-story vocabulary lacks everyday news words, so ` government` becomes ` go|ver|n|ment` and ` Republican` six pieces, and non-English text falls back to single bytes.

**(c)** On one core the tokenizer encodes **1.70 MiB/s** of OpenWebText (5.70 MiB/s of TinyStories), so the Pile (825 GB) would take about **5.4 days** on one core, or about **8.5 h** at the 25.7 MiB/s measured with 16 processes.

**(d)** Both vocabularies (10,000 and 32,000 IDs) are below 2^16 = 65,536, so every ID fits in `uint16`. It is the smallest NumPy integer type that fits, and half the size of `int32` (OWT train: 5.1 GiB instead of 10.2 GiB), which matters because the arrays are memory-mapped and read over and over during training.

## Details

### (a) Compression ratio

| tokenizer | documents | bytes/token, 10 docs | per-doc range | bytes/token, 1,000 docs | whole train file (from (d)) |
|---|---|---|---|---|---|
| TinyStories | TinyStories | **4.14** | 3.83–4.84 | 4.09 | 4.12 |
| OpenWebText | OpenWebText | **4.31** | 4.05–4.64 | 4.39 | 4.37 |
| OpenWebText | TinyStories | 4.00 | 3.72–4.25 | 3.98 | – |
| TinyStories | OpenWebText | 3.31 | 3.05–3.52 | 3.18 | – |

- The 10-document estimates are close to the 1,000-document and whole-file values: within 0.08 bytes/token for both matched pairs.
- **Each tokenizer is best on its own data**, as expected, though in a lopsided way:
  - The OWT tokenizer on TinyStories costs only 3.5% more tokens than the TinyStories tokenizer, even though most of its 32K vocab is spent on things TinyStories never uses. It just lacks some story-specific tokens such as ` Lily` or ` Timmy` (see `bpe_owt.md`).
  - The other way around costs 30–38% more tokens.
- OWT reaches only slightly higher compression (4.31 vs 4.14) with 3.2× the vocab. Web text is far more varied: in the 1,000-document sample, 1.05M pretokens include 57,933 distinct ones.

### (b) OpenWebText under the TinyStories tokenizer

Over 1,000 OWT validation documents (about 5 MB):

| | TinyStories tokenizer | OpenWebText tokenizer |
|---|---|---|
| tokens | 1,580,082 | 1,145,637 |
| mean bytes per token | 3.18 | 4.39 |
| tokens per pretoken (word) | 1.51 | 1.10 |
| words that are a single token | 73.5% | 93.2% |
| tokens that are a single byte | 23.1% | 15.8% |
| distinct token IDs used | 8,477 (85% of vocab) | 29,147 (91% of vocab) |

What happens:
- **Common English words still work.** Function words and simple vocabulary (` the`, ` power`, ` money`, ` light`) are single tokens under both, which is why 73.5% of words still map to one token.
- **News and adult vocabulary fragments into 3–6 pieces.** These are the words that cost the most extra tokens overall:

  | word | TinyStories pieces | count in sample |
  |---|---|---|
  | ` government` | ` go\|ver\|n\|ment` | 550 |
  | ` American` | ` A\|mer\|ic\|an` | 313 |
  | ` Republican` | ` R\|ep\|ub\|l\|ic\|an` | 177 |
  | ` women` | ` w\|om\|en` | 422 |
  | ` information` | ` inf\|orm\|ation` | 387 |
  | ` technology` | ` te\|ch\|n\|olog\|y` | 153 |

  The OWT tokenizer has each of these as a single token. The pieces don't follow morphology (` go|ver|n|ment`): they are whatever fragments happened to be frequent in children's stories.
- **Names, abbreviations and proper nouns fragment too**:
  - ` Nova Scotia` → ` No|va| Sc|ot|ia`
  - ` (CBC)` → ` |(|C|B|C|)`
  - ` McLean` → ` M|c|Le|an`
- **Non-English text falls back to raw bytes.** ` самопровозглашенным` is 39 bytes (19 Cyrillic letters × 2 + a space) and becomes **39 tokens**, one per byte, under the TinyStories tokenizer, against 15 under OWT. TinyStories contains almost no Cyrillic, so no merges were ever learned for it.
- Encoding never fails, because every byte is in the base vocabulary. The cost is purely length: longer sequences, plus a model that must assemble meaning from many sub-word fragments.

Example passage, the start of the first sampled document. The TinyStories tokenizer uses 118 tokens and the OWT tokenizer 89, so 33% more:

```
TinyStories: ...| P|ower| rat|es| in| No|va| Sc|ot|ia| ... | de|vice|s| ... | prog|r|am| manager| with| E|ffic|ien|cy| ...
OpenWebText: ...| Power| rates| in| Nova| Scotia| ... | devices| ... | program| manager| with| Eff|iciency| ...
```

### (c) Throughput

Measured on one process, using a new tokenizer for each run so it starts with an empty cache. Each tokenizer encoded the first 20 MiB of its own validation file.

| | TinyStories | OpenWebText |
|---|---|---|
| `encode` | **5.70 MiB/s** (3.5 s) | **1.70 MiB/s** (11.8 s) |
| `encode_iterable` (same text, line by line) | 2.58 MiB/s (7.7 s) | 1.19 MiB/s (16.8 s) |
| identical IDs from both / exact roundtrip | yes / yes | yes / yes |
| BPE cache hit rate (LRU, 10,000 entries) | 99.7% | 88.9% |
| Pile at this rate, 1 core | 38 h | 5.4 days |

Parallel rates came from encoding the full files in (d), with 16 workers:

| | TinyStories train | OWT train |
|---|---|---|
| rate | 77.0 MiB/s | 25.7 MiB/s |
| speedup over 1 core | 13.5× | 15.1× |
| Pile at this rate | 2.8 h | **8.5 h** |

- **OWT is 3.4× slower than TinyStories per byte** because the BPE cache misses far more often. Each miss runs the merge loop in `_bpe`.
  - TinyStories needed only 13.6K cache misses for 5.05M words: a small, repetitive vocabulary.
  - OWT needed 487K misses for 4.4M words: more distinct words, plus long rare strings such as URLs, numbers and foreign text.
  - The Pile is web, code and paper text, much closer to OWT, so the OWT rate is the right basis for the estimate.
- **Parallel speedup is almost linear (15.1× on 16 cores).** The workers share nothing and the file is cut at `<|endoftext|>`, so 16 cores would bring the Pile down to about 8.5 h. The 1-core numbers are a slight underestimate: each worker keeps its cache across 16 MiB chunks, so it runs warmer than in the 20 MiB cold-cache test.
- **`encode_iterable` is slower** for a reason the data shows.
  - It costs about 4.2 s extra on TinyStories and 5.0 s on OWT, for the same 20 MiB. A roughly constant cost per byte points to one extra regex pass over the text.
  - `_safe_cut` runs the GPT-2 pattern over each buffered line to find the last complete pretoken, and then `encode` runs it again.
  - On TinyStories, where almost every BPE lookup hits the cache, regex matching dominates, so this roughly doubles the time.
  - It could be avoided by pretokenizing once and keeping the matches, if `encode_iterable` speed ever matters. Encoding the training data in (d) used `encode` on chunks instead.

### (d) Encoded datasets

| dataset | input | tokens | bytes/token | documents (`<\|endoftext\|>`) | `.npy` size | wall (16 workers) |
|---|---|---|---|---|---|---|
| TinyStories train | 2.07 GiB | 541,229,347 | 4.12 | 2,717,699 | 1.01 GiB | 27.6 s |
| TinyStories valid | 21.5 MiB | 5,465,883 | 4.12 | 27,630 | 10.4 MiB | 0.5 s |
| OWT train | 11.10 GiB | 2,727,120,452 | 4.37 | 2,399,397 | 5.08 GiB | 7.4 min |
| OWT valid | 276.6 MiB | 66,401,098 | 4.37 | 59,059 | 126.7 MiB | 11.9 s |

- Files on the container: `data/tokenized/{ts,owt}_{train,valid}.npy`, each with a `.json` of stats next to it. Load one with `np.load(path, mmap_mode="r")`.
- **Checks** (all passed on all four files):
  - dtype is `uint16` and the shape matches the number of tokens written;
  - the highest ID is below the vocab size;
  - two random chunks per file were re-encoded from scratch, matched the stored IDs exactly, and decoded back to the original text.
  - Since chunks are cut just before `<|endoftext|>`, chunked encoding gives the same IDs as encoding each file whole.
- **Memory:** each worker peaked at about 220 MiB. The main process reported 5.6 GiB on OWT train, but that is the memory-mapped `.npy` pages touched by the final checks. Those pages are file-backed and the OS can drop them; the process doesn't actually need that memory.
- **Why `uint16`:** IDs top out at 31,999 < 65,535. Compared with the default `int64` from `np.array(list_of_ints)`, it cuts OWT train from 20.3 GiB to 5.1 GiB, and halves it relative to `int32`. A smaller array also means less disk and less page cache, and more of it is read per I/O when batches are sampled during training.
