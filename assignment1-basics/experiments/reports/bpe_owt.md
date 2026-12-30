# BPE training on TinyStories and OpenWebText

Deliverables: `train_bpe_tinystories` and `train_bpe_expts_owt`.
Raw run outputs (ignored by git) are under `experiments/outputs/`:
`bpe_tinystories/20261228-162546/` and `autodl_owt/latest/` (OWT run copied back from autoDL).

## Setup

| | TinyStories | OpenWebText |
|---|---|---|
| Input | `TinyStoriesV2-GPT4-train.txt`, 2.07 GiB | `owt_train.txt`, 11.10 GiB |
| vocab_size / special tokens | 10,000 / `<\|endoftext\|>` | 32,000 / `<\|endoftext\|>` |
| Machine | local WSL2, 24 CPUs, 16 worker processes | autoDL container, 16 vCPU quota, 62 GiB limit, 16 workers |
| Code | `train_bpe.py` as committed in `2fbdea0` | `2fbdea0` |
| Profiler | none | py-spy at 50 Hz (small overhead) |

The two runs used different machines, so per-phase times are comparable within a run, not across runs.

## Writeup answers

### `train_bpe_tinystories`

- **Time and memory:** 24.8 s, with peak RSS of 2.9 GiB (main process plus all pretokenization workers).
- **Longest token:** `' accomplishment'`, 15 bytes. Close behind are `' disappointment'` and `' responsibility'` (also 15) and `' uncomfortable'` (14).
  - It makes sense: TinyStories uses a small, repetitive vocabulary, so long but common words in children's stories get merged all the way into single tokens.
  - The leading space is part of the token because the GPT-2 pretokenization regex attaches it to the word that follows.
- **Profile:** pretokenization dominates, at 22.3 s of 24.8 s (90%). It is regex matching (`regex.findall` with the GPT-2 pattern) inside the workers.
  - The merge loop takes 2.4 s (10%) and building the pair index 0.14 s.
  - Merge speed rises over the run, from about 700 merges/s in the first 1,000 to about 19,000 merges/s at the end. Early merges such as `' t'` or `'he'` touch most distinct words; late merges touch only a few.

### `train_bpe_expts_owt`

**(a) Time, memory, longest token**

- **Time and memory:** 11.4 min (684.9 s), with peak RSS of 9.5 GiB, which is 15% of the 62 GiB container limit. There were no OOM kills.
  - The peak is the main process at the end of the merge loop. The pretokenization workers peaked at about 5.3 GiB in total.
- **Longest tokens** (64 bytes each):
  - `'ÃÂ'` repeated 16 times;
  - a run of 64 `-` characters.
- **Does it make sense?** As a result of web data, yes. As language, no.
  - `ÃÂ` is mojibake. UTF-8 text gets mis-decoded as Latin-1 and re-encoded, sometimes many times over, which turns every non-ASCII character into long runs of this pattern. Scraped pages contain a lot of it.
  - `Ã` and `Â` count as letters (`\p{L}`), so the pretokenizer keeps each whole run as a single pretoken, and BPE then learns the run as a unit.
  - The rest of the top 10 is similar boilerplate: separator lines made of `-`, `_`, `=`, `.`, `*` and `—`.
  - The longest real words are 17–19 bytes: `' disproportionately'`, `' telecommunications'`, `' counterterrorism'`.

**(b) Comparing the TinyStories and OWT tokenizers**

| | TinyStories | OWT |
|---|---|---|
| Learned tokens | 9,743 | 31,743 |
| Mean learned-token length | 5.79 bytes | 6.34 bytes |
| Longest token | `' accomplishment'` (a word) | mojibake / separator lines |
| Tokens that aren't valid UTF-8 on their own | 130 | 210 |

- **Shared tokens:** 72.5% of TinyStories' learned tokens (7,062) also appear in the OWT vocab, and 85% of those shared tokens are lowercase English words or word pieces.
- **Order of learning:** the two diverge early. The first 100 learned tokens overlap 67%, the first 1,000 overlap 51%, and the first 5,000 overlap 43%.
- **Tokens only TinyStories learns** (2,681):
  - character names and nursery words: `' Lily'`, `' Mia'`, `' Timmy'`, `' Kitty'`, `' Fluffy'`, `' Mommy'`, `'Suddenly'`;
  - pieces of a small repetitive vocabulary: `' laug'`, `' decid'`, `' gir'`.
- **Tokens only OWT learns** (24,681):
  - proper nouns from news: `' Trump'`, `' American'`, `' United'`, `' US'`;
  - numbers and years: `'00'`, `'000'`, `' 19'`, `' 20'`, `' 201'`;
  - markup and code punctuation: `' ('`, `' $'`, `' ['`, `'//'`, `' ='`, `'__'`;
  - non-ASCII text: Cyrillic letters, `'é'`, `'–'`, `' …'`, `' £'`, curly quotes, soft hyphens (333 tokens, plus 80 partial UTF-8 pieces).

TinyStories spends its vocabulary on a narrow domain, so even its fragments are pieces of the same few words. OWT's distribution is far broader. It needs tokens for names, numbers, formatting and other scripts, and it learns artifacts of the scraped data, such as the mojibake.

## Where the time goes: the bottleneck moves with the data

| Phase | TinyStories | OWT |
|---|---|---|
| `pretokenize_file` | 22.3 s (**90%**) | 108.6 s (16%) |
| `build_pair_index` | 0.14 s (0.6%) | 31.7 s (4.6%) |
| merge loop | 2.4 s (10%) | 544.4 s (**79%**) |
| &nbsp;&nbsp;`merge_pair` | 1.85 s | 470.0 s |
| &nbsp;&nbsp;`pop_most_frequent_pair` | 0.50 s | 63.0 s |

- **Pretokenization** grows with the number of bytes: 5.4× more data took 4.9× more time, on different hardware.
- **The merge loop** grows with the number of distinct pretokens that contain each merged pair. Web text has vastly more distinct words (names, numbers, typos, URLs, other languages), so merge cost rose about 225× for 3.3× more merges.
- **Merge speed** on OWT rose from 4 merges/s (first 1,000) to about 350 merges/s at the end, so a tqdm ETA taken at the start (31 h) is very misleading.
  - There are sharp, regular slowdowns near 5k, 7k, 10k, 16k and 25k merges. For example, the window ending at 16k ran at 56 merges/s, against about 200 for its neighbours. The likely cause is Python's garbage collector making full passes over tens of millions of tuples and heap entries. This has not been tested.
- **Hot spots inside `merge_pair`** (py-spy, OWT run):

  | Where | Share of `merge_pair` |
  |---|---|
  | Heap pushes for pairs whose counts changed (`heappush` + `_Desc` objects) | ~21% |
  | Building old/new pair lists for each affected word | ~19% |
  | Updating pair counts | ~15% |
  | Updating the `pair_to_words` sets | ~12% |

- **Memory during the merge loop:** main-process RSS grew steadily from 2.2 GiB to 9.5 GiB. Most of that is outdated heap entries (lazy deletion), plus new word tuples.

## History: why OWT needed a rewrite

The first implementation (`a9a8f2b`/`830b054`) ran TinyStories in 122 s with a 7.6 GiB peak, but hung on OWT:

1. It used one chunk per process, so each of the 16 workers got about 0.7 GB of raw text.
2. Each worker decoded its chunk into one `str` and then split it with `re.split`. That meant two full copies of the text, at up to 4 bytes per character as soon as one emoji appeared (PEP 393). Each worker reached about 3.6 GB, and the 16 together 57–59 GiB.
3. While pickling their `Counter[tuple[bytes, ...]]` results, a worker was OOM-killed by the 62 GiB container limit.
4. `multiprocessing.Pool` replaced the dead worker silently, and `pool.map` waited forever. The run sat at a flat 22 GiB for hours.

The rewrite (`2fbdea0`) changed four things:

- **Chunking:** 64 MiB chunks, independent of the number of processes; results are merged as they arrive, with a cap on how many can wait in memory.
- **Lighter workers:** documents are split lazily; pretokens are counted as `str` with `findall`, and converted to byte tuples once in the main process.
- **Failing instead of hanging:** `ProcessPoolExecutor` raises an error when a worker dies.
- **Faster merges:** a max-heap with lazy deletion replaced the full scan over all pairs on every merge.

**Results of the rewrite:**
- TinyStories went from 122 s to 25 s, and from 7.6 GiB to 2.9 GiB peak, with byte-identical merges.
- OWT now finishes in 11.4 min.

## Caveats

- The OWT time includes py-spy sampling at 50 Hz. Use `PROFILER=none bash experiments/run_bpe_experiments.sh owt` for a clean headline number.
- In these two runs, `ru_maxrss largest worker` is wrong (9.46 GiB for OWT). The driver ran `git` after training, and that subprocess inherited the main process's RSS. This is fixed now: the commit is recorded before training. The real per-worker peak was about 335 MiB.
