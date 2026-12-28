"""Byte-level BPE training.

Pipeline:
  1. pretokenize_file: cut the file into many small chunks (aligned to a special
     token), pretokenize them in a process pool, and stream the per-chunk counts
     back into one Counter[str]. Memory per worker is bounded by chunk_bytes, not
     by file_size / num_processes.
  2. build_pair_index: convert distinct pretokens to tuples of byte tokens and
     build pair -> count, pair -> {word ids}, and a max-heap of pairs.
  3. merge loop: pop the most frequent pair (ties broken by the lexicographically
     greatest pair) from the heap with lazy deletion, then update only the words
     that contain it.
"""

from __future__ import annotations

import heapq
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import regex as re
from tqdm import tqdm

from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
COMPILED_PAT = re.compile(PAT)

# One shared object per byte value, so pretoken tuples don't each allocate their own.
BYTE_TOKENS: tuple[bytes, ...] = tuple(bytes([i]) for i in range(256))

DEFAULT_CHUNK_BYTES = 64 * 2**20  # target size of one pretokenization task
PARALLEL_MIN_BYTES = 8 * 2**20  # below this, pretokenize in-process (no pool startup cost)

Pair = tuple[bytes, bytes]


# --------------------------------------------------------------------------- #
# Vocab
# --------------------------------------------------------------------------- #
def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    offset = len(special_tokens)
    vocab = {i: st.encode("utf-8") for i, st in enumerate(special_tokens)}
    for i in range(256):
        vocab[i + offset] = BYTE_TOKENS[i]
    return vocab


# --------------------------------------------------------------------------- #
# Pretokenization
# --------------------------------------------------------------------------- #
def special_token_pattern(special_tokens: list[str]) -> re.Pattern | None:
    if not special_tokens:
        return None
    # longest first so overlapping special tokens match greedily
    ordered = sorted(special_tokens, key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in ordered))


def iter_segments(text: str, special_pat: re.Pattern | None) -> Iterator[str]:
    """Yield the non-empty pieces of `text` between special tokens, one at a time.

    Unlike re.split, this never materializes a second full copy of the text.
    """
    if special_pat is None:
        if text:
            yield text
        return
    pos = 0
    for m in special_pat.finditer(text):
        if m.start() > pos:
            yield text[pos : m.start()]
        pos = m.end()
    if pos < len(text):
        yield text[pos:]


def pre_tokenize(text: str, special_tokens: list[str]) -> Counter[str]:
    """Count pretokens (as str) in `text`, never matching across special tokens."""
    counts: Counter[str] = Counter()
    special_pat = special_token_pattern(special_tokens)
    for segment in iter_segments(text, special_pat):
        counts.update(COMPILED_PAT.findall(segment))  # C-level counting
    return counts


def pre_tokenize_worker(args: tuple[str, list[str], int, int]) -> Counter[str]:
    input_path, special_tokens, start, end = args
    with open(input_path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    text = data.decode("utf-8", errors="ignore")
    del data  # don't hold raw bytes and decoded str at the same time
    return pre_tokenize(text, special_tokens)


def pretokenize_file(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_processes: int,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> Counter[str]:
    input_path = os.fspath(input_path)
    file_size = os.path.getsize(input_path)

    num_chunks = max(1, math.ceil(file_size / chunk_bytes))
    if num_processes > 1 and file_size >= PARALLEL_MIN_BYTES:
        num_chunks = max(num_chunks, num_processes)  # keep every worker busy on mid-sized files

    split_token = special_tokens[0].encode("utf-8") if special_tokens else b"<|endoftext|>"
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, split_token)
    tasks = [(input_path, special_tokens, s, e) for s, e in zip(boundaries[:-1], boundaries[1:])]

    total: Counter[str] = Counter()
    if num_processes <= 1 or len(tasks) == 1:
        for t in tasks:
            total.update(pre_tokenize_worker(t))
        return total

    workers = min(num_processes, len(tasks))
    max_in_flight = 2 * workers  # bounds how many finished-but-unmerged results can pile up in this process
    task_iter = iter(tasks)
    pending: set = set()

    with ProcessPoolExecutor(max_workers=workers) as ex, tqdm(total=len(tasks), desc="pretokenize", unit="chunk") as bar:

        def refill() -> None:
            while len(pending) < max_in_flight:
                t = next(task_iter, None)
                if t is None:
                    return
                pending.add(ex.submit(pre_tokenize_worker, t))

        refill()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    total.update(fut.result())
                except BrokenProcessPool as e:
                    raise RuntimeError(
                        "A pretokenization worker died abruptly (most likely killed for exceeding "
                        f"the memory limit). Try a smaller chunk_bytes (currently {chunk_bytes / 2**20:.0f} MiB) "
                        "or fewer num_processes."
                    ) from e
                bar.update(1)
            del done
            refill()
    return total


# --------------------------------------------------------------------------- #
# Pair index + heap
# --------------------------------------------------------------------------- #
class _Desc:
    """Wraps a pair so that heapq (a min-heap) pops the lexicographically *greatest* pair first."""

    __slots__ = ("pair",)

    def __init__(self, pair: Pair):
        self.pair = pair

    def __lt__(self, other: "_Desc") -> bool:
        return self.pair > other.pair

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.pair == other.pair


HeapEntry = tuple[int, _Desc]  # (-count, pair): smallest = highest count, then greatest pair


def build_pair_index(
    pretoken_counts: Counter[str],
) -> tuple[list[tuple[bytes, ...]], list[int], dict[Pair, int], defaultdict[Pair, set[int]], list[HeapEntry]]:
    """Return words (as byte-token tuples), their counts, pair counts, pair -> word ids, and the heap."""
    words: list[tuple[bytes, ...]] = []
    counts: list[int] = []
    pair_counts: dict[Pair, int] = defaultdict(int)
    pair_to_words: defaultdict[Pair, set[int]] = defaultdict(set)
    get_byte = BYTE_TOKENS.__getitem__

    for wid, (s, c) in enumerate(pretoken_counts.items()):
        word = tuple(map(get_byte, s.encode("utf-8")))
        words.append(word)
        counts.append(c)
        for pair in zip(word, word[1:]):
            pair_counts[pair] += c
            pair_to_words[pair].add(wid)

    pair_counts = dict(pair_counts)
    heap = [(-c, _Desc(p)) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    return words, counts, pair_counts, pair_to_words, heap


def pop_most_frequent_pair(heap: list[HeapEntry], pair_counts: dict[Pair, int]) -> Pair | None:
    """Pop until an entry matches the pair's current count (older entries are stale)."""
    while heap:
        neg_count, d = heapq.heappop(heap)
        if pair_counts.get(d.pair) == -neg_count:
            return d.pair
    return None


def merge_pair(
    pair: Pair,
    words: list[tuple[bytes, ...]],
    counts: list[int],
    pair_counts: dict[Pair, int],
    pair_to_words: defaultdict[Pair, set[int]],
    heap: list[HeapEntry],
) -> None:
    a, b = pair
    merged = a + b  # one shared object for every occurrence
    changed: set[Pair] = set()

    for wid in pair_to_words.pop(pair, ()):
        word = words[wid]
        c = counts[wid]

        new_word: list[bytes] = []
        i, n = 0, len(word)
        while i < n:
            if i + 1 < n and word[i] == a and word[i + 1] == b:
                new_word.append(merged)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new = tuple(new_word)
        words[wid] = new

        old_pairs = list(zip(word, word[1:]))
        new_pairs = list(zip(new, new[1:]))
        for p in old_pairs:
            pair_counts[p] -= c
            changed.add(p)
        for p in new_pairs:
            pair_counts[p] = pair_counts.get(p, 0) + c
            changed.add(p)
        new_set = set(new_pairs)
        for p in set(old_pairs) - new_set:
            if p != pair:
                pair_to_words[p].discard(wid)
        for p in new_set:
            pair_to_words[p].add(wid)

    pair_counts.pop(pair, None)
    changed.discard(pair)
    for p in changed:
        c = pair_counts.get(p, 0)
        if c > 0:
            heapq.heappush(heap, (-c, _Desc(p)))
        else:
            pair_counts.pop(p, None)
            if not pair_to_words.get(p):
                pair_to_words.pop(p, None)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """kwargs: num_processes (default 8), chunk_bytes (default 64 MiB)."""
    num_processes: int = kwargs.get("num_processes", 8)
    chunk_bytes: int = kwargs.get("chunk_bytes", DEFAULT_CHUNK_BYTES)

    vocab = initialize_vocab(special_tokens)
    merges: list[Pair] = []

    pretoken_counts = pretokenize_file(input_path, special_tokens, num_processes, chunk_bytes)
    words, counts, pair_counts, pair_to_words, heap = build_pair_index(pretoken_counts)
    del pretoken_counts

    num_merges = max(0, vocab_size - len(vocab))
    for _ in tqdm(range(num_merges), desc="merge", unit="merge"):
        pair = pop_most_frequent_pair(heap, pair_counts)
        if pair is None:
            break
        vocab[len(vocab)] = pair[0] + pair[1]
        merges.append(pair)
        merge_pair(pair, words, counts, pair_counts, pair_to_words, heap)

    return vocab, merges
