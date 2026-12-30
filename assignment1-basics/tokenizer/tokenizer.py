"""Byte-level BPE tokenizer: split on special tokens, pretokenize with the GPT-2 regex,
apply merges in order of creation, map bytes to IDs."""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterable, Iterator
from functools import lru_cache

import regex as re

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
BYTE_TOKENS = tuple(bytes([i]) for i in range(256))
CACHE_SIZE = 10_000  # bounded so encode_iterable stays low-memory
INF = float("inf")


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.vocab_inv = {b: i for i, b in self.vocab.items()}
        self.ranks = {pair: r for r, pair in enumerate(merges)}
        self.special_tokens = sorted(set(special_tokens or []), key=len, reverse=True)  # longest first
        for st in self.special_tokens:
            b = st.encode("utf-8")
            if b not in self.vocab_inv:
                self.vocab_inv[b] = i = max(self.vocab, default=-1) + 1
                self.vocab[i] = b
        self.special_pat = (
            re.compile("(" + "|".join(map(re.escape, self.special_tokens)) + ")") if self.special_tokens else None
        )
        self.bpe = lru_cache(maxsize=CACHE_SIZE)(self._bpe)  # pretoken -> IDs

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        """Load vocab.pkl (dict[int, bytes]) and merges.pkl (list[tuple[bytes, bytes]])."""
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    def _bpe(self, pretoken: str) -> list[int]:
        parts = [BYTE_TOKENS[b] for b in pretoken.encode("utf-8")]
        ranks = self.ranks
        while len(parts) > 1:
            # Earliest merge present in the word.
            best = min(zip(parts, parts[1:]), key=lambda p: ranks.get(p, INF))
            if best not in ranks:
                break
            a, b = best
            out, i, n = [], 0, len(parts)
            while i < n:
                if i < n - 1 and parts[i] == a and parts[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return [self.vocab_inv[p] for p in parts]

    def _encode_text(self, text: str) -> list[int]:
        """Encode text with no special tokens."""
        return [i for m in PAT.finditer(text) for i in self.bpe(m.group())]

    def encode(self, text: str) -> list[int]:
        ids = []
        for i, part in enumerate(self.special_pat.split(text) if self.special_pat else [text]):
            if i % 2:  # odd pieces are the captured special tokens
                ids.append(self.vocab_inv[part.encode("utf-8")])
            elif part:
                ids.extend(self._encode_text(part))
        return ids

    def _safe_cut(self, buf: str) -> int:
        """Largest `cut` such that buf[:cut] encodes the same whatever text follows buf."""
        # Hold back a suffix that could start a (longer) special token.
        limit = len(buf)
        for k in range(min(len(buf), len(self.special_tokens[0]) - 1 if self.special_tokens else 0), 0, -1):
            if any(t.startswith(buf[-k:]) for t in self.special_tokens):
                limit -= k
                break
        head = buf[:limit]
        # Hold back the last pretoken after the last special token: more text could change it.
        start = max((m.end() for m in self.special_pat.finditer(head)), default=0) if self.special_pat else 0
        last = 0
        for m in PAT.finditer(head, start):
            last = m.start()
        return last if start < limit else limit

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazy encode; same IDs as encode("".join(iterable)), even across chunk boundaries."""
        buf = ""
        for chunk in iterable:
            buf += chunk
            cut = self._safe_cut(buf)
            if cut:
                yield from self.encode(buf[:cut])
                buf = buf[cut:]
        if buf:
            yield from self.encode(buf)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
