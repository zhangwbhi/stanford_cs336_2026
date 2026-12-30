"""Experiment driver for the BPE training deliverables (TinyStories, OpenWebText).

Runs `tokenizer.train_bpe.train_bpe` and records:
  * wall-clock time, split into phases (see "Phase timing" below)
  * peak memory of main process + pretokenization workers, logged periodically
    against the container memory limit, with OOM-kill detection
  * serialized vocab / merges (exact pickle + human-readable text)
  * longest tokens, token-length statistics, sanity checks
  * optional cProfile of the main process (--profile)

Phase timing: at startup the driver wraps module-level functions in
`tokenizer.train_bpe` (pretokenize_file, find_chunk_boundaries,
build_pair_index, pop_most_frequent_pair, merge_pair) with lightweight timers.
The source file is not edited; names that don't exist are skipped and reported.
The overhead is one perf_counter pair per call, so it is always on.

Memory: RSS of main + workers is sampled every 0.2 s and logged every 30 s
against the container (cgroup) limit. If the cgroup OOM-kill counter rises,
the run is aborted with exit code 3 instead of hanging.

Outputs (in --out-dir):
  vocab.pkl, merges.pkl      exact dict[int, bytes] / list[tuple[bytes, bytes]]
  vocab.json, merges.txt     human-readable (GPT-2 byte->unicode encoding)
  metrics.json               machine-readable numbers
  report.md                  summary to read / paste into the writeup
  profile.txt, profile.prof  only with --profile
  run.log                    copy of console output (incl. periodic memory lines)

Usually launched through experiments/run_bpe_experiments.sh, which also
handles data download and py-spy (whole-process-tree) profiling.
"""

from __future__ import annotations

import argparse
import cProfile
import functools
import io
import json
import logging
import os
import pickle
import platform
import pstats
import resource
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import tokenizer.train_bpe as tb  # noqa: E402

log = logging.getLogger("bpe_experiment")


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def fmt_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PiB"


def fmt_dur(s: float) -> str:
    return f"{s:.1f} s ({s / 60:.2f} min, {s / 3600:.3f} h)"


# --------------------------------------------------------------------------- #
# Memory monitoring
# --------------------------------------------------------------------------- #
class CgroupMemory:
    """Container memory limit / usage / OOM-kill counter (cgroup v2 or v1).

    In a container (e.g. autoDL), psutil.virtual_memory() reports the *host*,
    so the real budget has to come from the cgroup. All methods return None
    when the value is unavailable (e.g. bare metal, WSL without limits).
    """

    V2 = Path("/sys/fs/cgroup")
    V1 = Path("/sys/fs/cgroup/memory")

    def __init__(self) -> None:
        if (self.V2 / "memory.max").exists():
            self.version = 2
            self._limit, self._usage = self.V2 / "memory.max", self.V2 / "memory.current"
            self._events = self.V2 / "memory.events"
        elif (self.V1 / "memory.limit_in_bytes").exists():
            self.version = 1
            self._limit, self._usage = self.V1 / "memory.limit_in_bytes", self.V1 / "memory.usage_in_bytes"
            self._events = self.V1 / "memory.oom_control"
        else:
            self.version = None

    @staticmethod
    def _read_int(path: Path) -> int | None:
        try:
            return int(path.read_text().strip())
        except (OSError, ValueError):  # "max" means unlimited
            return None

    def limit(self) -> int | None:
        if self.version is None:
            return None
        lim = self._read_int(self._limit)
        # v1 reports a huge number when unlimited; treat anything >= host RAM as "no limit"
        if lim is None or lim >= psutil.virtual_memory().total:
            return None
        return lim

    def usage(self) -> int | None:
        return None if self.version is None else self._read_int(self._usage)

    def oom_kills(self) -> int | None:
        if self.version is None:
            return None
        try:
            for line in self._events.read_text().splitlines():
                key, _, val = line.partition(" ")
                if key == "oom_kill":
                    return int(val)
        except (OSError, ValueError):
            pass
        return None


class PeakMemoryMonitor:
    """Samples RSS of this process + all descendants in a background thread.

    * Tracks the peak of the *sum* (what must fit in RAM) and when it happened.
    * Logs a line every `log_interval` seconds against the container's real
      memory limit, so run.log shows how memory evolved even if the run dies.
    * Watches the cgroup OOM-kill counter. If it rises during the run, logs an
      error and (with abort_on_oom) interrupts the main thread, so a pool that
      lost a worker can't hang silently for hours.
    """

    def __init__(self, interval: float = 0.2, log_interval: float = 30.0, abort_on_oom: bool = True):
        self.interval = interval
        self.log_interval = log_interval
        self.abort_on_oom = abort_on_oom
        self.cgroup = CgroupMemory()
        self.limit = self.cgroup.limit()
        self.oom_baseline = self.cgroup.oom_kills()
        self.oom_kills_during_run = 0
        self.oom_detected = False
        self.peak_total = 0
        self.peak_main = 0
        self.peak_total_t = 0.0
        self.peak_cgroup = 0
        self.peak_workers = 0
        self._t0 = time.perf_counter()
        self._last_log = self._t0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._proc = psutil.Process(os.getpid())

    def budget_str(self) -> str:
        if self.limit is not None:
            return f"container limit {fmt_bytes(self.limit)} (cgroup v{self.cgroup.version})"
        return f"no container limit found; host RAM {fmt_bytes(psutil.virtual_memory().total)}"

    def _check_oom(self) -> None:
        kills = self.cgroup.oom_kills()
        if kills is None or self.oom_baseline is None:
            return
        new = kills - self.oom_baseline
        if new > self.oom_kills_during_run:
            self.oom_kills_during_run = new
            log.error(
                f"OOM KILL detected in this container ({new} since start). A worker was most likely "
                "killed for exceeding the memory limit."
            )
            if self.abort_on_oom and not self.oom_detected:
                self.oom_detected = True
                log.error("aborting run (disable with --no-abort-on-oom)")
                kill_children()  # a broken pool fails fast instead of draining its queue on shutdown
                os.kill(os.getpid(), signal.SIGINT)  # wakes the main thread even if it's blocked in a pool wait

    def _sample(self) -> None:
        try:
            main = self._proc.memory_info().rss
            children = self._proc.children(recursive=True)
        except psutil.Error:
            return
        total = main
        for child in children:
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        cg = self.cgroup.usage()
        now = time.perf_counter()
        self.peak_main = max(self.peak_main, main)
        self.peak_workers = max(self.peak_workers, len(children))
        if cg is not None:
            self.peak_cgroup = max(self.peak_cgroup, cg)
        if total > self.peak_total:
            self.peak_total = total
            self.peak_total_t = now - self._t0
        self._check_oom()
        if self.log_interval > 0 and now - self._last_log >= self.log_interval:
            self._last_log = now
            if self.limit is not None:
                budget = (
                    f"RSS {100 * total / self.limit:.0f}% of limit {fmt_bytes(self.limit)}"
                    + (f" | cgroup usage incl. page cache {fmt_bytes(cg)}" if cg is not None else "")
                )
            else:
                budget = f"system available {fmt_bytes(psutil.virtual_memory().available)}"
            oom = f" | oom_kills {self.oom_kills_during_run}" if self.oom_baseline is not None else ""
            log.info(
                f"[mem t={now - self._t0:7.0f}s] total RSS {fmt_bytes(total)} "
                f"(main {fmt_bytes(main)}, {len(children)} children) | {budget}{oom}"
            )

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemoryMonitor":
        self._t0 = time.perf_counter()
        self._last_log = self._t0
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def kill_children() -> None:
    for child in psutil.Process(os.getpid()).children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass


def rusage_peaks() -> dict[str, int]:
    """ru_maxrss is KiB on Linux, bytes on macOS."""
    scale = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_self_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
        "ru_maxrss_largest_child_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
    }


# --------------------------------------------------------------------------- #
# Phase timing (wraps module-level names in tokenizer.train_bpe; does not edit it)
# --------------------------------------------------------------------------- #
# Setup phases, in call order. Sub-entries are nested inside their parent (not added to the sum).
SETUP_FUNCTIONS = ["pretokenize_file", "build_pair_index"]
SETUP_SUBFUNCTIONS = {"pretokenize_file": ["find_chunk_boundaries"]}
LOOP_FUNCTIONS = ["pop_most_frequent_pair", "merge_pair"]
# First of these that exists marks "one merge step" (anchors the loop start and merge-rate tracking).
MERGE_STEP_CANDIDATES = ["pop_most_frequent_pair", "merge_pair"]
TIMED_FUNCTIONS = SETUP_FUNCTIONS + [f for subs in SETUP_SUBFUNCTIONS.values() for f in subs] + LOOP_FUNCTIONS


class PhaseTimer:
    def __init__(self, module, mark_every: int = 1000):
        self.module = module
        self.mark_every = mark_every
        self.totals: dict[str, float] = defaultdict(float)
        self.calls: Counter[str] = Counter()
        self.first_start: dict[str, float] = {}
        self.wrapped: list[str] = []
        self.missing: list[str] = []
        self.merge_step: str | None = None
        self.merge_marks: list[tuple[int, float]] = []  # (merges done, perf_counter)

    def record(self, name: str, start: float, end: float) -> None:
        self.totals[name] += end - start
        self.calls[name] += 1
        self.first_start.setdefault(name, start)
        if name == self.merge_step and self.calls[name] % self.mark_every == 0:
            self.merge_marks.append((self.calls[name], end))

    def _wrap_function(self, name: str) -> None:
        fn = getattr(self.module, name, None)
        if not callable(fn):
            self.missing.append(name)
            return
        timer = self

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timer.record(name, start, time.perf_counter())

        setattr(self.module, name, wrapped)
        self.wrapped.append(name)

    def install(self) -> "PhaseTimer":
        for name in TIMED_FUNCTIONS:
            self._wrap_function(name)
        self.merge_step = next((n for n in MERGE_STEP_CANDIDATES if n in self.wrapped), None)
        return self

    def summarize(self, t0: float, t_end: float) -> dict:
        total = t_end - t0
        out: dict = {
            "wrapped": self.wrapped,
            "missing": self.missing,
            "merge_step_function": self.merge_step,
            "total_s": total,
            "function_totals_s": dict(self.totals),
            "function_calls": dict(self.calls),
        }
        if self.merge_step is None:
            return out
        t_merge = self.first_start.get(self.merge_step, t_end)
        before = t_merge - t0
        merge_loop = t_end - t_merge

        phases: dict[str, float | None] = {"before_first_merge": before}
        for fn in SETUP_FUNCTIONS:
            phases[f"  {fn}"] = self.totals.get(fn)
            for sub in SETUP_SUBFUNCTIONS.get(fn, []):
                phases[f"    of which {sub}"] = self.totals.get(sub)
        phases["  other setup"] = before - sum(self.totals.get(fn, 0.0) for fn in SETUP_FUNCTIONS)
        phases["merge_loop"] = merge_loop
        loop_fns = [f for f in LOOP_FUNCTIONS if f in self.totals]
        for fn in loop_fns:
            phases[f"  {fn}"] = self.totals.get(fn)
        phases["  other loop overhead (vocab/merges append, tqdm, ...)"] = merge_loop - sum(
            self.totals[f] for f in loop_fns
        )
        out["phases_s"] = phases

        rates = []
        prev_n, prev_t = 0, t_merge
        for n, t in self.merge_marks:
            dt = t - prev_t
            rates.append({"merges_upto": n, "window_s": dt, "merges_per_s": (n - prev_n) / dt if dt > 0 else None})
            prev_n, prev_t = n, t
        out["merge_rate"] = rates
        return out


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


def _is_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def analyze(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str],
    vocab_size: int,
    top_k: int,
) -> dict:
    values = list(vocab.values())
    value_set = set(values)
    id_of = {v: k for k, v in vocab.items()}
    special_bytes = {s.encode("utf-8") for s in special_tokens}
    learned = [v for v in values if v not in special_bytes]

    by_len = sorted(learned, key=len, reverse=True)
    length_hist = Counter(len(v) for v in learned)

    # Sanity checks -- failures here are worth investigating, not just ignoring.
    checks = {
        "vocab_size_matches_request": len(vocab) == vocab_size,
        "ids_are_contiguous_0_to_n-1": sorted(vocab) == list(range(len(vocab))),
        "no_duplicate_token_bytes": len(value_set) == len(values),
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
        "longest_tokens": [{"bytes_len": len(v), "token": show(v), "id": id_of[v]} for v in by_len[:top_k]],
        "mean_token_len_bytes": sum(map(len, learned)) / max(len(learned), 1),
        "token_length_histogram": dict(sorted(length_hist.items())),
        "num_tokens_with_leading_space": sum(v.startswith(b" ") for v in learned),
        "num_non_utf8_tokens": sum(1 for v in learned if not _is_utf8(v)),
        "first_merges": [f"{show(a)} + {show(b)}" for a, b in merges[:top_k]],
        "last_merges": [f"{show(a)} + {show(b)}" for a, b in merges[-top_k:]],
        "sanity_checks": checks,
    }


def profile_summary(prof: cProfile.Profile, out_dir: Path, n: int = 30) -> list[tuple[str, float, int]]:
    """Dump cProfile output; return cumulative time of functions in the student's module."""
    prof.dump_stats(str(out_dir / "profile.prof"))
    buf = io.StringIO()
    stats = pstats.Stats(prof, stream=buf).strip_dirs()
    buf.write("==== sorted by cumulative time ====\n")
    stats.sort_stats("cumulative").print_stats(n)
    buf.write("\n==== sorted by own time (tottime) ====\n")
    stats.sort_stats("tottime").print_stats(n)
    (out_dir / "profile.txt").write_text(buf.getvalue())

    rows = []
    for (filename, _line, func), (_cc, ncalls, _tt, ct, _callers) in pstats.Stats(prof).stats.items():  # type: ignore[attr-defined]
        if filename.endswith("train_bpe.py"):
            rows.append((func, ct, ncalls))
    return sorted(rows, key=lambda r: -r[1])[:15]


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_report(metrics: dict, out_dir: Path) -> str:
    a = metrics["analysis"]
    m = metrics["memory"]
    cfg = metrics["config"]
    ph = metrics["phase_timing"]
    lines = [
        f"# BPE training: {cfg['name']}",
        "",
        f"- Date: {metrics['timestamp']}   git: `{metrics['git_commit']}`",
        f"- Input: `{cfg['input']}` ({fmt_bytes(metrics['input_size_bytes'])})",
        f"- vocab_size={cfg['vocab_size']}, special_tokens={cfg['special_tokens']}, num_processes={cfg['num_processes']}, "
        f"chunk={fmt_bytes(cfg['chunk_bytes']) if cfg['chunk_bytes'] else 'n/a'}",
        f"- Host: {metrics['host']['cpu_count']} CPUs, {fmt_bytes(metrics['host']['total_ram_bytes'])} RAM, "
        f"Python {metrics['host']['python']}",
        f"- Profiler: {cfg['profiler']}",
        "",
        "## Resources",
        "",
        "| metric | value |",
        "|---|---|",
        f"| wall time | {fmt_dur(metrics['wall_time_s'])} |",
        f"| peak RSS, main + workers (sampled) | {fmt_bytes(m['peak_total_rss_bytes'])} at t={m['peak_total_at_s']:.0f}s |",
        f"| peak RSS, main process (sampled) | {fmt_bytes(m['peak_main_rss_bytes'])} |",
        f"| max concurrent child processes seen | {m['max_children_seen']} |",
        f"| container memory limit | {fmt_bytes(m['container_limit_bytes']) if m['container_limit_bytes'] else 'none found'} |",
        f"| peak cgroup usage (incl. page cache) | {fmt_bytes(m['peak_cgroup_usage_bytes']) if m['peak_cgroup_usage_bytes'] else 'n/a'} |",
        f"| OOM kills during run | {m['oom_kills_during_run']} |",
        f"| ru_maxrss self | {fmt_bytes(m['ru_maxrss_self_bytes'])} |",
        f"| ru_maxrss largest worker | {fmt_bytes(m['ru_maxrss_largest_child_bytes'])} |",
        f"| throughput | {metrics['input_size_bytes'] / 2**20 / metrics['wall_time_s']:.2f} MiB/s |",
        "",
    ]
    if cfg["profiler"] != "none":
        lines += [
            f"_Note: run under {cfg['profiler']}, which adds overhead (cProfile mostly in the merge loop). "
            "Use a run with profiler=none for the headline time._",
            "",
        ]

    # ---- phases
    lines += ["## Phase timing", ""]
    if "phases_s" in ph:
        total = ph["total_s"]
        lines += ["| phase | seconds | % of total |", "|---|---|---|"]
        for k, v in ph["phases_s"].items():
            if v is None:
                continue
            label = k.replace("  ", "&nbsp;&nbsp;")
            lines.append(f"| {label} | {v:.2f} | {100 * v / total:.1f}% |")
        lines.append("")
        if ph.get("merge_rate"):
            rates = [r for r in ph["merge_rate"] if r["merges_per_s"]]
            if rates:
                peak = max(r["merges_per_s"] for r in rates)
                lines += ["Merge throughput per window (merges/s):", "", "```"]
                for r in rates:
                    bar = "#" * max(1, round(40 * r["merges_per_s"] / peak))
                    lines.append(f"<= {r['merges_upto']:>6} | {r['merges_per_s']:>8.1f} | {bar}")
                lines += ["```", ""]
    else:
        lines += ["_No merge-step function found to anchor phases; raw totals below._", ""]
    if ph["missing"]:
        lines += [f"_Not timed (name not found in tokenizer/train_bpe.py): {', '.join(ph['missing'])}_", ""]
    lines += ["Raw totals: " + ", ".join(f"`{k}` {v:.2f}s × {ph['function_calls'][k]}" for k, v in ph["function_totals_s"].items()), ""]

    # ---- vocab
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

    if metrics.get("cprofile_top"):
        lines += [
            "",
            "## cProfile (main process, cumulative, functions in train_bpe.py)",
            "",
            "Worker processes are not visible to cProfile; use the py-spy flame graph for those.",
            "",
            "| function | cum time (s) | calls |",
            "|---|---|---|",
        ]
        lines += [f"| `{name}` | {ct:.2f} | {n} |" for name, ct, n in metrics["cprofile_top"]]
        lines += ["", "Full listing: `profile.txt` (or `snakeviz profile.prof`)."]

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
    p.add_argument("--name", default=None, help="label for the report (default: input file stem)")
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    p.add_argument("--num-processes", type=int, default=min(os.cpu_count() or 1, 16))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments" / "outputs" / "bpe_run")
    p.add_argument("--profile", action="store_true", help="run main process under cProfile (slower)")
    p.add_argument("--profiler-label", default=None, help="recorded in the report (set by the bash runner)")
    p.add_argument("--chunk-mb", type=float, default=None,
                   help="pretokenization chunk size in MiB (default: train_bpe's DEFAULT_CHUNK_BYTES)")
    p.add_argument("--mem-log-interval", type=float, default=30.0, help="seconds between memory log lines (0=off)")
    p.add_argument("--no-abort-on-oom", dest="abort_on_oom", action="store_false",
                   help="keep running if the container's OOM-kill counter rises")
    p.add_argument("--top-k", type=int, default=20, help="rows in longest-token / merge tables")
    return p.parse_args()


def setup_logging(out_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


def git_commit() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "tokenizer"], capture_output=True, text=True
        ).stdout.strip()
        return out + ("+dirty(tokenizer)" if dirty else "")
    except Exception:
        return "unknown"


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.out_dir)
    name = args.name or args.input.stem
    profiler = args.profiler_label or ("cprofile" if args.profile else "none")

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}\nRun experiments/run_bpe_experiments.sh to download it.")

    input_size = args.input.stat().st_size
    log.info(f"run         : {name}")
    log.info(f"input       : {args.input} ({fmt_bytes(input_size)})")
    log.info(f"vocab_size  : {args.vocab_size}   special_tokens: {args.special_tokens}")
    chunk_bytes = int(args.chunk_mb * 2**20) if args.chunk_mb else getattr(tb, "DEFAULT_CHUNK_BYTES", None)
    log.info(f"processes   : {args.num_processes}   chunk: {fmt_bytes(chunk_bytes) if chunk_bytes else 'n/a'}   profiler: {profiler}")
    log.info(f"out_dir     : {args.out_dir}")

    # Before training: a subprocess forked from a large main process would inherit its RSS and
    # pollute ru_maxrss of children (RUSAGE_CHILDREN) with a bogus "largest worker" value.
    commit = git_commit()

    timer = PhaseTimer(tb).install()
    log.info(f"phase timers: wrapped {timer.wrapped}; missing {timer.missing}")

    train_kwargs = {"num_processes": args.num_processes}
    if args.chunk_mb:
        train_kwargs["chunk_bytes"] = chunk_bytes

    prof = cProfile.Profile() if args.profile else None
    mem = PeakMemoryMonitor(log_interval=args.mem_log_interval, abort_on_oom=args.abort_on_oom)
    log.info(f"memory      : {mem.budget_str()}")
    try:
        with mem:
            t0 = time.perf_counter()
            if prof:
                prof.enable()
            vocab, merges = tb.train_bpe(str(args.input), args.vocab_size, args.special_tokens, **train_kwargs)
            if prof:
                prof.disable()
            t_end = time.perf_counter()
    except BaseException as e:
        kill_children()
        if mem.oom_detected or mem.oom_kills_during_run:
            log.error(
                f"run aborted after an OOM kill; peak RSS {fmt_bytes(mem.peak_total)} at t={mem.peak_total_t:.0f}s "
                f"({mem.budget_str()}). Try a smaller --chunk-mb or fewer --num-processes. ({type(e).__name__}: {e})"
            )
            sys.exit(3)
        raise
    wall = t_end - t0

    log.info(f"training done in {fmt_dur(wall)}")
    log.info(f"peak RSS (main + workers): {fmt_bytes(mem.peak_total)} at t={mem.peak_total_t:.0f}s")

    save_outputs(vocab, merges, args.out_dir)
    log.info("saved vocab.{pkl,json} and merges.{pkl,txt}")

    metrics = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "config": {
            "name": name,
            "input": str(args.input),
            "vocab_size": args.vocab_size,
            "special_tokens": args.special_tokens,
            "num_processes": args.num_processes,
            "chunk_bytes": chunk_bytes,
            "profiler": profiler,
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
            "peak_total_at_s": mem.peak_total_t,
            "peak_main_rss_bytes": mem.peak_main,
            "max_children_seen": mem.peak_workers,
            "container_limit_bytes": mem.limit,
            "peak_cgroup_usage_bytes": mem.peak_cgroup or None,
            "oom_kills_during_run": mem.oom_kills_during_run,
            **rusage_peaks(),
        },
        "phase_timing": timer.summarize(t0, t_end),
        "analysis": analyze(vocab, merges, args.special_tokens, args.vocab_size, args.top_k),
        "cprofile_top": profile_summary(prof, args.out_dir) if prof else None,
    }
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    report = write_report(metrics, args.out_dir)
    log.info("\n" + report)

    failed = [k for k, ok in metrics["analysis"]["sanity_checks"].items() if not ok]
    if failed:
        log.warning(f"SANITY CHECKS FAILED: {failed}")
    log.info(f"report: {args.out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
