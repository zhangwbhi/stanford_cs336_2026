"""Experiment driver for the `train_bpe_tinystories` deliverable.

Runs the student's `tokenizer.train_bpe.train_bpe` on TinyStories and records:
  * wall-clock time
  * peak memory (main process + pretokenization worker processes)
  * serialized vocab / merges (exact pickle + human-readable text)
  * longest tokens and token-length statistics
  * optional cProfile breakdown (to answer "what part takes the most time?")

Everything is written to --out-dir:
  vocab.pkl, merges.pkl      exact dict[int, bytes] / list[tuple[bytes, bytes]]
  vocab.json, merges.txt     human-readable (GPT-2 byte->unicode encoding)
  metrics.json               machine-readable numbers
  report.md                  summary to read / paste into the writeup
  profile.txt, profile.prof  only with --profile
  run.log                    copy of console output

Usage (from assignment1-basics/):
  # quick smoke test on the small validation split
  uv run python experiments/train_bpe_tinystories.py \
      --input data/TinyStoriesV2-GPT4-valid.txt --out-dir experiments/outputs/bpe_ts_valid

  # the real run
  uv run python experiments/train_bpe_tinystories.py --profile
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import logging
import os
import pickle
import pstats
import platform
import resource
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tokenizer.train_bpe import train_bpe  # noqa: E402

log = logging.getLogger("bpe_tinystories")


# --------------------------------------------------------------------------- #
# Memory monitoring
# --------------------------------------------------------------------------- #
class PeakMemoryMonitor:
    """Samples RSS of this process + all descendants in a background thread.

    `resource.getrusage` only gives the max of each process individually; this
    gives the peak of the *sum*, which is what actually has to fit in RAM.
    """

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.peak_total = 0
        self.peak_main = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._proc = psutil.Process(os.getpid())

    def _sample(self) -> None:
        try:
            main = self._proc.memory_info().rss
            total = main
            for child in self._proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            return
        self.peak_main = max(self.peak_main, main)
        self.peak_total = max(self.peak_total, total)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemoryMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def rusage_peaks() -> dict[str, int]:
    """ru_maxrss is KiB on Linux, bytes on macOS."""
    scale = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_self_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
        "ru_maxrss_largest_child_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
    }


# --------------------------------------------------------------------------- #
# Serialization helpers
# --------------------------------------------------------------------------- #
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Printable-unicode stand-in for every byte (same convention as GPT-2)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


B2U = gpt2_bytes_to_unicode()


def to_printable(b: bytes) -> str:
    return "".join(B2U[x] for x in b)


def save_outputs(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], out_dir: Path) -> None:
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(out_dir / "merges.pkl", "wb") as f:
        pickle.dump(merges, f)
    with open(out_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({to_printable(v): k for k, v in vocab.items()}, f, ensure_ascii=False, indent=0)
    with open(out_dir / "merges.txt", "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{to_printable(a)} {to_printable(b)}\n")


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def show(b: bytes) -> str:
    """Readable form of a token for the report (escapes whitespace / invalid utf-8)."""
    try:
        return repr(b.decode("utf-8"))
    except UnicodeDecodeError:
        return repr(b)


def analyze(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str],
    vocab_size: int,
    top_k: int,
) -> dict:
    values = list(vocab.values())
    special_bytes = {s.encode("utf-8") for s in special_tokens}
    value_set = set(values)
    learned = [v for v in values if v not in special_bytes]

    by_len = sorted(learned, key=len, reverse=True)
    length_hist = Counter(len(v) for v in learned)

    # Sanity checks -- failures here are worth investigating, not just ignoring.
    checks = {
        "vocab_size_matches_request": len(vocab) == vocab_size,
        "ids_are_contiguous_0_to_n-1": sorted(vocab) == list(range(len(vocab))),
        "no_duplicate_token_bytes": len(set(values)) == len(values),
        "all_256_bytes_present": all(bytes([i]) in value_set for i in range(256)),
        "special_tokens_present": all(s in value_set for s in special_bytes),
        "num_merges_equals_vocab_minus_base": len(merges) == len(vocab) - 256 - len(special_tokens),
        "every_merge_result_in_vocab": all((a + b) in value_set for a, b in merges),
        "no_special_token_substring_learned": not any(
            s in v for v in learned for s in special_bytes if len(v) > 1
        ),
    }

    return {
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "longest_token_len_bytes": len(by_len[0]) if by_len else 0,
        "longest_tokens": [
            {"bytes_len": len(v), "token": show(v), "id": next(k for k, x in vocab.items() if x == v)}
            for v in by_len[:top_k]
        ],
        "mean_token_len_bytes": sum(map(len, learned)) / max(len(learned), 1),
        "token_length_histogram": dict(sorted(length_hist.items())),
        "num_tokens_with_leading_space": sum(v.startswith(b" ") for v in learned),
        "num_non_utf8_tokens": sum(1 for v in learned if not _is_utf8(v)),
        "first_merges": [f"{show(a)} + {show(b)}" for a, b in merges[:top_k]],
        "last_merges": [f"{show(a)} + {show(b)}" for a, b in merges[-top_k:]],
        "sanity_checks": checks,
    }


def _is_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def profile_summary(prof: cProfile.Profile, out_dir: Path, n: int = 25) -> str:
    prof.dump_stats(str(out_dir / "profile.prof"))
    buf = io.StringIO()
    stats = pstats.Stats(prof, stream=buf).strip_dirs()
    buf.write("==== sorted by cumulative time ====\n")
    stats.sort_stats("cumulative").print_stats(n)
    buf.write("\n==== sorted by own (tottime) ====\n")
    stats.sort_stats("tottime").print_stats(n)
    text = buf.getvalue()
    (out_dir / "profile.txt").write_text(text)
    return text


def top_tracked_functions(prof: cProfile.Profile) -> list[tuple[str, float, int]]:
    """Cumulative time for functions defined in the student's train_bpe module."""
    stats = pstats.Stats(prof)
    rows = []
    for (filename, _line, func), (_cc, ncalls, _tt, ct, _callers) in stats.stats.items():  # type: ignore[attr-defined]
        if filename.endswith("train_bpe.py") or func in {"map", "find_chunk_boundaries"}:
            rows.append((f"{Path(filename).name}:{func}", ct, ncalls))
    return sorted(rows, key=lambda r: -r[1])[:12]


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def fmt_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PiB"


def fmt_dur(s: float) -> str:
    return f"{s:.1f} s ({s / 60:.2f} min, {s / 3600:.3f} h)"


def write_report(metrics: dict, out_dir: Path, tracked: list | None) -> str:
    a = metrics["analysis"]
    m = metrics["memory"]
    lines = [
        "# BPE training on TinyStories",
        "",
        f"- Date: {metrics['timestamp']}",
        f"- Input: `{metrics['config']['input']}` ({fmt_bytes(metrics['input_size_bytes'])})",
        f"- vocab_size={metrics['config']['vocab_size']}, special_tokens={metrics['config']['special_tokens']}, "
        f"num_processes={metrics['config']['num_processes']}",
        f"- Host: {metrics['host']['cpu_count']} CPUs, {fmt_bytes(metrics['host']['total_ram_bytes'])} RAM, "
        f"Python {metrics['host']['python']}",
        "",
        "## Resources",
        "",
        "| metric | value |",
        "|---|---|",
        f"| wall time | {fmt_dur(metrics['wall_time_s'])} |",
        f"| peak RSS, main + workers (sampled) | {fmt_bytes(m['peak_total_rss_bytes'])} |",
        f"| peak RSS, main process (sampled) | {fmt_bytes(m['peak_main_rss_bytes'])} |",
        f"| ru_maxrss self | {fmt_bytes(m['ru_maxrss_self_bytes'])} |",
        f"| ru_maxrss largest worker | {fmt_bytes(m['ru_maxrss_largest_child_bytes'])} |",
        f"| throughput | {metrics['input_size_bytes'] / 2**20 / metrics['wall_time_s']:.2f} MiB/s |",
        "",
    ]
    if metrics["config"]["profile"]:
        lines.append(
            "_Note: run under cProfile, which inflates wall time (mostly in the merge loop). "
            "Re-run without `--profile` for the number to report._"
        )
        lines.append("")

    lines += [
        "## Vocabulary",
        "",
        f"- final vocab size: {a['vocab_size']}  (merges: {a['num_merges']})",
        f"- longest token: **{a['longest_token_len_bytes']} bytes** -> {a['longest_tokens'][0]['token'] if a['longest_tokens'] else '-'}",
        f"- mean learned-token length: {a['mean_token_len_bytes']:.2f} bytes",
        f"- tokens starting with a space: {a['num_tokens_with_leading_space']}",
        f"- tokens that are not valid UTF-8 on their own: {a['num_non_utf8_tokens']}",
        "",
        "### Longest tokens",
        "",
        "| # | id | bytes | token |",
        "|---|---|---|---|",
    ]
    for i, t in enumerate(a["longest_tokens"], 1):
        lines.append(f"| {i} | {t['id']} | {t['bytes_len']} | `{t['token']}` |")

    lines += ["", "### Token length histogram (bytes: count)", "", "```"]
    peak = max(a["token_length_histogram"].values() or [1])
    for L, c in a["token_length_histogram"].items():
        lines.append(f"{L:>3} | {c:>6} | {'#' * max(1, round(40 * c / peak))}")
    lines += ["```", "", "### First merges", ""]
    lines += [f"{i}. `{s}`" for i, s in enumerate(a["first_merges"], 1)]
    lines += ["", "### Last merges", ""]
    lines += [f"- `{s}`" for s in a["last_merges"]]

    lines += ["", "## Sanity checks", ""]
    for k, ok in a["sanity_checks"].items():
        lines.append(f"- [{'x' if ok else ' '}] {k}{'' if ok else '  <-- FAILED'}")

    if tracked:
        lines += [
            "",
            "## Profile (cumulative time, main process)",
            "",
            "`pool.map` time = waiting on pretokenization workers; the rest is the merge loop.",
            "",
            "| function | cum time (s) | calls |",
            "|---|---|---|",
        ]
        lines += [f"| `{name}` | {ct:.2f} | {n} |" for name, ct, n in tracked]
        lines += ["", "Full listing: `profile.txt` (or `uv run snakeviz profile.prof`)."]

    lines += [
        "",
        "## Writeup notes (fill in)",
        "",
        "- Time / memory in one sentence:",
        "- Longest token and whether it makes sense:",
        "- Which phase dominates and why:",
        "",
    ]
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "TinyStoriesV2-GPT4-train.txt")
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    p.add_argument("--num-processes", type=int, default=min(os.cpu_count() or 1, 16))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments" / "outputs" / "bpe_tinystories")
    p.add_argument("--profile", action="store_true", help="run under cProfile (slower)")
    p.add_argument("--top-k", type=int, default=20, help="rows in longest-token / merge tables")
    return p.parse_args()


def setup_logging(out_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.out_dir)

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}\nSee README.md for the TinyStories download commands (put files in ./data).")

    input_size = args.input.stat().st_size
    log.info(f"input       : {args.input} ({fmt_bytes(input_size)})")
    log.info(f"vocab_size  : {args.vocab_size}   special_tokens: {args.special_tokens}")
    log.info(f"processes   : {args.num_processes}   profile: {args.profile}")
    log.info(f"out_dir     : {args.out_dir}")

    prof = cProfile.Profile() if args.profile else None
    with PeakMemoryMonitor() as mem:
        t0 = time.perf_counter()
        if prof:
            prof.enable()
        vocab, merges = train_bpe(
            str(args.input), args.vocab_size, args.special_tokens, num_processes=args.num_processes
        )
        if prof:
            prof.disable()
        wall = time.perf_counter() - t0

    log.info(f"training done in {fmt_dur(wall)}")
    log.info(f"peak RSS (main + workers): {fmt_bytes(mem.peak_total)}")

    save_outputs(vocab, merges, args.out_dir)
    log.info("saved vocab.{pkl,json} and merges.{pkl,txt}")

    analysis = analyze(vocab, merges, args.special_tokens, args.vocab_size, args.top_k)
    tracked = None
    if prof:
        profile_summary(prof, args.out_dir)
        tracked = top_tracked_functions(prof)

    metrics = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "input": str(args.input),
            "vocab_size": args.vocab_size,
            "special_tokens": args.special_tokens,
            "num_processes": args.num_processes,
            "profile": args.profile,
        },
        "host": {
            "cpu_count": os.cpu_count(),
            "total_ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "input_size_bytes": input_size,
        "wall_time_s": wall,
        "memory": {
            "peak_total_rss_bytes": mem.peak_total,
            "peak_main_rss_bytes": mem.peak_main,
            **rusage_peaks(),
        },
        "analysis": analysis,
        "profile_top": tracked,
    }
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    report = write_report(metrics, args.out_dir, tracked)
    log.info("\n" + report)

    failed = [k for k, ok in analysis["sanity_checks"].items() if not ok]
    if failed:
        log.warning(f"SANITY CHECKS FAILED: {failed}")
    log.info(f"report: {args.out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
