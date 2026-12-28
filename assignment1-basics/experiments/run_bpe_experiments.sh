#!/usr/bin/env bash
# Run BPE-training experiments with profiling. Intended for autoDL (16 CPU / 62 GB),
# works anywhere.
#
# Usage (from anywhere; paths are resolved relative to assignment1-basics/):
#   bash experiments/run_bpe_experiments.sh <target> [<target> ...]
#
# Targets:
#   smoke        TinyStories valid, vocab 1000        (seconds; checks the pipeline + profiler)
#   owt-smoke    OpenWebText valid, vocab 32000       (minutes; rehearsal for the full OWT run)
#   tinystories  TinyStories train, vocab 10000
#   owt          OpenWebText train, vocab 32000
#   download     only fetch data (all files)
#
# Environment knobs (all optional):
#   PROFILER=auto|pyspy|cprofile|none   default auto: py-spy if it works, else cProfile
#   NUM_PROCS=16                        worker processes passed to train_bpe (default: the container's
#                                       CPU quota if one is set, else nproc)
#   CHUNK_MB=64                         pretokenization chunk size in MiB (default: train_bpe's default);
#                                       lower it if a run is aborted for running out of memory
#   ABORT_ON_OOM=1                      0 = keep running when the container's OOM-kill counter rises
#   DATA_DIR=data                       repo-relative; may be a symlink (on autoDL: data ->
#                                       /root/autodl-tmp/data/stanford_cs336_2026/assignment1)
#   OUT_ROOT=experiments/outputs        where run folders go
#   PY=/path/to/python                  default: .venv/bin/python (after `uv sync`), else python3
#   HF_BASE=https://huggingface.co      on autoDL, https://hf-mirror.com is usually faster
#   PYSPY_RATE=50                       py-spy samples/sec (lower = less overhead on long runs)
#   PYSPY_FORMAT=flamegraph|speedscope  flamegraph -> .svg (open in browser);
#                                       speedscope -> .json (per-process timelines, speedscope.app)
#
# Profiling:
#   * Phase timers are always on inside the Python driver (cheap): pretokenize_file (incl.
#     find_chunk_boundaries), build_pair_index, and the merge loop (pop_most_frequent_pair,
#     merge_pair), plus merges/s over time. See the "Phase timing" table in report.md.
#   * pyspy: samples the whole process tree (main + pretokenization workers), so it shows where
#     the workers spend time, which cProfile cannot. Install with `uv pip install py-spy`
#     (or `pip install py-spy`). Needs ptrace permission; autoDL containers run as root and
#     usually allow it. If it doesn't work, the script falls back to cProfile.
#   * cprofile: main process only; deterministic, higher overhead in the merge loop.
#
# Memory: the driver logs RSS against the container's memory limit every 30 s and, if the
# container's OOM-kill counter rises, kills the workers and exits with code 3 (reported below).
#
# Each run writes to $OUT_ROOT/bpe_<target>/<timestamp>/ and updates a `latest` symlink.
# Long runs: launch inside tmux/screen, or
#   nohup bash experiments/run_bpe_experiments.sh owt > owt.nohup.log 2>&1 &

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PROFILER="${PROFILER:-auto}"
# nproc often reports the host's cores inside a container; prefer the CFS quota when it is lower.
cpu_quota() {
  local q="" p=""
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    read -r q p < /sys/fs/cgroup/cpu.max
  elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]]; then
    q="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)"; p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
  fi
  if [[ "$q" =~ ^[0-9]+$ && "$p" =~ ^[0-9]+$ ]] && (( q > 0 && p > 0 )); then echo $(( (q + p - 1) / p )); fi
}
default_procs() {
  local n c
  n="$(nproc)"; c="$(cpu_quota)"
  if [[ -n "$c" ]] && (( c < n )); then echo "$c"; else echo "$n"; fi
}
NUM_PROCS="${NUM_PROCS:-$(default_procs)}"
CHUNK_MB="${CHUNK_MB:-}"
ABORT_ON_OOM="${ABORT_ON_OOM:-1}"
DATA_DIR="${DATA_DIR:-data}"
# Fail early on a dangling symlink (e.g. autodl-tmp not mounted) instead of a confusing wget/mkdir error.
if [[ -L "$DATA_DIR" && ! -d "$DATA_DIR" ]]; then
  echo "ERROR: $DATA_DIR is a symlink to $(readlink "$DATA_DIR"), which does not exist (data disk not mounted?)" >&2
  exit 1
fi
mkdir -p "$DATA_DIR"
DATA_REAL="$(readlink -f "$DATA_DIR")"
OUT_ROOT="${OUT_ROOT:-experiments/outputs}"
HF_BASE="${HF_BASE:-https://huggingface.co}"
PYSPY_RATE="${PYSPY_RATE:-50}"
PYSPY_FORMAT="${PYSPY_FORMAT:-flamegraph}"
DRIVER="experiments/train_bpe_experiment.py"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ----------------------------------------------------------------------------- python
resolve_python() {
  if [[ -n "${PY:-}" ]]; then return; fi
  if [[ ! -x .venv/bin/python ]] && command -v uv >/dev/null 2>&1; then
    log "creating .venv with uv sync"
    uv sync -q
  fi
  if [[ -x .venv/bin/python ]]; then PY="$REPO/.venv/bin/python"; else PY="$(command -v python3)"; fi
  "$PY" -c "import regex, tqdm, psutil" 2>/dev/null \
    || die "$PY is missing regex/tqdm/psutil. Run 'uv sync' (or pip install -e .) first."
}

# ----------------------------------------------------------------------------- data
fetch() {  # fetch <url> <dest>; resumable, atomic
  local url="$1" dest="$2"
  [[ -s "$dest" ]] && { log "have $dest"; return; }
  mkdir -p "$(dirname "$dest")"
  log "downloading $url"
  wget -c -q --show-progress -O "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

fetch_gz() {  # fetch_gz <url-of-.gz> <dest-without-.gz>
  local url="$1" dest="$2"
  [[ -s "$dest" ]] && { log "have $dest"; return; }
  fetch "$url" "$dest.gz"
  log "decompressing $dest.gz"
  if command -v pigz >/dev/null 2>&1; then pigz -dc "$dest.gz" > "$dest.part"; else gzip -dc "$dest.gz" > "$dest.part"; fi
  mv "$dest.part" "$dest"
  rm -f "$dest.gz"
}

TS_TRAIN="$DATA_DIR/TinyStoriesV2-GPT4-train.txt"
TS_VALID="$DATA_DIR/TinyStoriesV2-GPT4-valid.txt"
OWT_TRAIN="$DATA_DIR/owt_train.txt"
OWT_VALID="$DATA_DIR/owt_valid.txt"

get_ts_train()  { fetch    "$HF_BASE/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt" "$TS_TRAIN"; }
get_ts_valid()  { fetch    "$HF_BASE/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt" "$TS_VALID"; }
get_owt_train() { fetch_gz "$HF_BASE/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz" "$OWT_TRAIN"; }
get_owt_valid() { fetch_gz "$HF_BASE/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz" "$OWT_VALID"; }

# ----------------------------------------------------------------------------- profiler
PYSPY_BIN=""
resolve_profiler() {
  if [[ "$PROFILER" == "auto" || "$PROFILER" == "pyspy" ]]; then
    PYSPY_BIN="$(command -v py-spy || true)"
    [[ -z "$PYSPY_BIN" && -x .venv/bin/py-spy ]] && PYSPY_BIN="$REPO/.venv/bin/py-spy"
    if [[ -n "$PYSPY_BIN" ]] && "$PYSPY_BIN" record --subprocesses --nonblocking -r 20 -o /dev/null -f raw \
          -- "$PY" -c "sum(i * i for i in range(20_000_000))" >/dev/null 2>&1; then
      PROFILER="pyspy"
    elif [[ "$PROFILER" == "pyspy" ]]; then
      die "PROFILER=pyspy but py-spy is missing or lacks ptrace permission (try: uv pip install py-spy; run as root)."
    else
      log "py-spy unavailable or not permitted -> falling back to cProfile (main process only)"
      PROFILER="cprofile"
    fi
  fi
  case "$PROFILER" in pyspy|cprofile|none) ;; *) die "unknown PROFILER=$PROFILER" ;; esac
}

# ----------------------------------------------------------------------------- run
run_one() {  # run_one <target> <input> <vocab_size>
  local target="$1" input="$2" vocab="$3"
  local base="$OUT_ROOT/bpe_$target"
  local out="$base/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$out"
  ln -sfn "$(basename "$out")" "$base/latest"

  {
    echo "target=$target input=$input vocab_size=$vocab num_procs=$NUM_PROCS chunk_mb=${CHUNK_MB:-default} profiler=$PROFILER"
    echo "host=$(hostname) date=$(date -Is)"
    echo "git=$(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "python=$("$PY" -V 2>&1)"
    echo "data_dir=$DATA_DIR -> $DATA_REAL"
    echo "nproc=$(nproc) cpu_quota=$(cpu_quota || true) num_procs=$NUM_PROCS"; free -h; df -h "$DATA_REAL" "$OUT_ROOT" 2>/dev/null || true
  } > "$out/env.txt"

  local args=(--input "$input" --name "$target" --vocab-size "$vocab" --num-processes "$NUM_PROCS"
              --out-dir "$out" --profiler-label "$PROFILER")
  [[ -n "$CHUNK_MB" ]] && args+=(--chunk-mb "$CHUNK_MB")
  [[ "$ABORT_ON_OOM" == 0 ]] && args+=(--no-abort-on-oom)
  local cmd=("$PY" "$DRIVER" "${args[@]}")

  case "$PROFILER" in
    cprofile) cmd+=(--profile) ;;
    pyspy)
      local ext=svg; [[ "$PYSPY_FORMAT" == "speedscope" ]] && ext=json
      cmd=("$PYSPY_BIN" record --subprocesses --nonblocking -r "$PYSPY_RATE" -f "$PYSPY_FORMAT"
           -o "$out/pyspy.$ext" -- "${cmd[@]}") ;;
  esac

  log "=== $target -> $out"
  log "cmd: ${cmd[*]}"
  local t0=$SECONDS status=0
  # tqdm writes \r progress to stderr; keep it on the terminal but out of the log file
  "${cmd[@]}" 2> >(tee "$out/stderr.log" >&2) || status=$?
  local dt=$((SECONDS - t0))

  # Don't rely on the exit code alone: when wrapped by py-spy it may not be forwarded.
  if grep -q "run aborted after an OOM kill" "$out/run.log" 2>/dev/null; then
    status=3
  elif (( status == 0 )) && [[ ! -s "$out/report.md" ]]; then
    log "!!! exit code was 0 but no report.md was written"
    status=1
  fi

  if (( status != 0 )); then
    log "!!! $target FAILED (exit $status) after ${dt}s; see $out/run.log and $out/stderr.log"
    local oom_events
    oom_events="$(grep -h "^oom_kill " /sys/fs/cgroup/memory.events /sys/fs/cgroup/memory/memory.oom_control 2>/dev/null | head -n1 || true)"
    if (( status == 3 || status == 137 )); then
      log "!!! out-of-memory: the run was aborted or killed (container ${oom_events:-oom_kill n/a})."
      log "!!! retry with a smaller CHUNK_MB (current: ${CHUNK_MB:-default}) or fewer NUM_PROCS."
      log "!!! last memory lines from run.log:"
      grep "\[mem" "$out/run.log" | tail -n 5 || true
    fi
    return "$status"
  fi
  log "=== $target done in ${dt}s; report: $out/report.md"
  [[ "$PROFILER" == "pyspy" ]] && log "    flame graph: $out/pyspy.${ext:-svg}"
  [[ "$PROFILER" == "cprofile" ]] && log "    cProfile:    $out/profile.txt"
  return 0
}

# ----------------------------------------------------------------------------- main
# no target: print the header comment block as usage
(( $# > 0 )) || { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 1; }

resolve_python
needs_profiler=0
for t in "$@"; do [[ "$t" != download ]] && needs_profiler=1; done
(( needs_profiler )) && resolve_profiler

log "python=$PY profiler=$PROFILER num_procs=$NUM_PROCS chunk_mb=${CHUNK_MB:-default} data=$DATA_DIR (-> $DATA_REAL) out=$OUT_ROOT"
mem_limit="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo n/a)"
[[ "$mem_limit" =~ ^[0-9]+$ ]] && mem_limit="$(( mem_limit / 1024**3 )) GiB"
log "memory: container limit $mem_limit (free -h reports the host: $(free -h | awk '/Mem:/ {print $2}'))"

failed=()
for target in "$@"; do
  case "$target" in
    download)    get_ts_train; get_ts_valid; get_owt_train; get_owt_valid ;;
    smoke)       get_ts_valid;  run_one smoke       "$TS_VALID"  1000  || failed+=("$target") ;;
    tinystories) get_ts_train;  run_one tinystories "$TS_TRAIN"  10000 || failed+=("$target") ;;
    owt-smoke)   get_owt_valid; run_one owt-smoke   "$OWT_VALID" 32000 || failed+=("$target") ;;
    owt)         get_owt_train; run_one owt         "$OWT_TRAIN" 32000 || failed+=("$target") ;;
    *) die "unknown target '$target' (smoke|owt-smoke|tinystories|owt|download)" ;;
  esac
done

if (( ${#failed[@]} )); then log "FAILED: ${failed[*]}"; exit 1; fi
log "all done"
