#!/usr/bin/env bash
# Run the tokenizer experiments (handout section 2.7, `tokenizer_experiments`). Intended for a
# cloud container such as autoDL (16 CPU / 62 GB); works anywhere.
#
# Usage (from anywhere; paths are resolved relative to assignment1-basics/):
#   bash experiments/run_tokenizer_experiments.sh <target> [<target> ...]
#
# Targets (every target except `report` first finds both tokenizers, training any that is missing):
#   tokenizers    only find / train the tokenizers
#   smoke       small (a)-(c) + encode TinyStories valid      (about a minute; checks the pipeline)
#   analyze       (a) compression ratios, (b) OWT under the TinyStories tokenizer, (c) throughput
#   encode-valid  (d) TinyStories valid + OWT valid -> uint16 .npy  (minutes)
#   encode-train  (d) TinyStories train + OWT train -> uint16 .npy  (the long part)
#   encode        encode-valid + encode-train
#   all           analyze + encode
#   report        rebuild report.md of the run folder (done automatically after every run)
#
# All targets of one invocation write to one run folder:
#   $OUT_ROOT/<timestamp>/{analyze.json, encode_*.json, report.md, run.log}, and `latest` points to it.
# Token arrays go to $TOKENIZED_DIR/{ts,owt}_{train,valid}.npy (+ a .json with stats next to each).
#
# Tokenizers: each directory must hold vocab.pkl and merges.pkl (written by run_bpe_experiments.sh).
#   TS_TOK=dir      default: first that has the files of experiments/outputs/bpe_tinystories/latest,
#                   then experiments/outputs/bpe_tinystories/<timestamp>/ (newest first)
#   OWT_TOK=dir     default: same search under experiments/outputs/bpe_owt/, then experiments/outputs/autodl_owt/latest
#   TRAIN_MISSING=1 if a tokenizer is not found, train it with run_bpe_experiments.sh (PROFILER=none).
#                   TinyStories takes under a minute on 16 CPUs, OWT about 12 min. 0 = fail instead.
#
# Environment knobs (all optional):
#   NUM_PROCS=16           workers for encoding (default: the container's CPU quota if set, else nproc)
#   CHUNK_MB=16            text per encoding task; each worker holds ~10x this in memory at peak
#   DATA_DIR=data          repo-relative; may be a symlink to the data disk
#   TOKENIZED_DIR=$DATA_DIR/tokenized
#   OUT_ROOT=experiments/outputs/tokenizer_experiments
#   NUM_DOCS=10            documents sampled per dataset for (a)
#   EXTRA_DOCS=1000        larger sample, reported alongside (0 = off)
#   THROUGHPUT_MB=20       text used for the (c) single-process timing (per tokenizer)
#   SEED=0
#   FORCE=0                1 = re-encode even if the .npy already exists
#   PY=/path/to/python     default: .venv/bin/python (after `uv sync`), else python3
#   HF_BASE=https://huggingface.co   on autoDL, https://hf-mirror.com is usually faster
#
# Documents for (a)/(b) are sampled from the validation files (text the tokenizers were not
# trained on). Long runs: launch inside tmux/screen, or
#   nohup bash experiments/run_tokenizer_experiments.sh all > tok.nohup.log 2>&1 &

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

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
CHUNK_MB="${CHUNK_MB:-16}"
DATA_DIR="${DATA_DIR:-data}"
if [[ -L "$DATA_DIR" && ! -d "$DATA_DIR" ]]; then
  echo "ERROR: $DATA_DIR is a symlink to $(readlink "$DATA_DIR"), which does not exist (data disk not mounted?)" >&2
  exit 1
fi
TOKENIZED_DIR="${TOKENIZED_DIR:-$DATA_DIR/tokenized}"
OUT_ROOT="${OUT_ROOT:-experiments/outputs/tokenizer_experiments}"
NUM_DOCS="${NUM_DOCS:-10}"
EXTRA_DOCS="${EXTRA_DOCS:-1000}"
THROUGHPUT_MB="${THROUGHPUT_MB:-20}"
SEED="${SEED:-0}"
FORCE="${FORCE:-0}"
TRAIN_MISSING="${TRAIN_MISSING:-1}"
export HF_BASE="${HF_BASE:-https://huggingface.co}"
DRIVER="experiments/tokenizer_experiment.py"
BPE_RUNNER="experiments/run_bpe_experiments.sh"

TS_TRAIN="$DATA_DIR/TinyStoriesV2-GPT4-train.txt"
TS_VALID="$DATA_DIR/TinyStoriesV2-GPT4-valid.txt"
OWT_TRAIN="$DATA_DIR/owt_train.txt"
OWT_VALID="$DATA_DIR/owt_valid.txt"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ----------------------------------------------------------------------------- setup
resolve_python() {
  if [[ -n "${PY:-}" ]]; then return; fi
  if [[ ! -x .venv/bin/python ]] && command -v uv >/dev/null 2>&1; then
    log "creating .venv with uv sync"
    uv sync -q
  fi
  if [[ -x .venv/bin/python ]]; then PY="$REPO/.venv/bin/python"; else PY="$(command -v python3)"; fi
  "$PY" -c "import regex, tqdm, numpy" 2>/dev/null \
    || die "$PY is missing regex/tqdm/numpy. Run 'uv sync' (or pip install -e .) first."
}

need_data() {  # need_data <file>...; downloads everything missing via the BPE runner
  local f missing=0
  for f in "$@"; do [[ -s "$f" ]] || missing=1; done
  (( missing )) || return 0
  log "data missing ($*) -> downloading with $BPE_RUNNER download"
  DATA_DIR="$DATA_DIR" PY="$PY" bash "$BPE_RUNNER" download
}

has_tok() { [[ -s "$1/vocab.pkl" && -s "$1/merges.pkl" ]]; }

resolve_tok() {  # resolve_tok <var> <bpe target> <candidate>...; sets <var> or trains the tokenizer
  local var="$1" target="$2"; shift 2
  local d
  if [[ -n "${!var:-}" ]]; then
    has_tok "${!var}" || die "$var=${!var} has no vocab.pkl/merges.pkl"
    return
  fi
  for d in "$@"; do
    if has_tok "$d"; then printf -v "$var" '%s' "$(readlink -f "$d")"; return; fi
  done
  (( TRAIN_MISSING )) || die "no $target tokenizer found (looked in: $*); set $var or TRAIN_MISSING=1"
  log "no $target tokenizer found (looked in: $*) -> training it with $BPE_RUNNER $target"
  PROFILER=none NUM_PROCS="$NUM_PROCS" DATA_DIR="$DATA_DIR" PY="$PY" bash "$BPE_RUNNER" "$target"
  d="experiments/outputs/bpe_$target/latest"
  has_tok "$d" || die "training finished but $d has no vocab.pkl/merges.pkl"
  printf -v "$var" '%s' "$(readlink -f "$d")"
}

runs_newest_first() {  # run folders of a BPE target, newest first (folder names are timestamps)
  ls -1d "experiments/outputs/bpe_$1"/2*/ 2>/dev/null | sort -r || true
}

tokenizers() {  # idempotent: resolve_tok returns at once when the variable is already set
  # shellcheck disable=SC2046
  resolve_tok TS_TOK tinystories experiments/outputs/bpe_tinystories/latest $(runs_newest_first tinystories)
  # shellcheck disable=SC2046
  resolve_tok OWT_TOK owt experiments/outputs/bpe_owt/latest $(runs_newest_first owt) experiments/outputs/autodl_owt/latest
}

# ----------------------------------------------------------------------------- steps
FAILED=()

run_analyze() {  # run_analyze [extra args...]
  need_data "$TS_VALID" "$OWT_VALID"
  tokenizers
  log "=== analyze: TS_TOK=$TS_TOK OWT_TOK=$OWT_TOK"
  "$PY" "$DRIVER" analyze --ts-tok "$TS_TOK" --owt-tok "$OWT_TOK" \
    --ts-data "$TS_VALID" --owt-data "$OWT_VALID" --num-docs "$NUM_DOCS" --seed "$SEED" \
    --out-dir "$RUN_DIR" "$@" || FAILED+=(analyze)
}

encode_one() {  # encode_one <name> <tokenizer dir> <input> [<output dir>]
  local name="$1" tok="$2" input="$3" outdir="${4:-$TOKENIZED_DIR}"
  local out="$outdir/$name.npy"
  if [[ -s "$out" && -s "${out%.npy}.json" && "$FORCE" != 1 ]]; then
    log "have $out (FORCE=1 to redo); reusing its stats"
    cp "${out%.npy}.json" "$RUN_DIR/encode_$name.json"
    return
  fi
  log "=== encode $name: $input -> $out"
  local t0=$SECONDS
  "$PY" "$DRIVER" encode --tok "$tok" --input "$input" --output "$out" --name "$name" \
    --num-processes "$NUM_PROCS" --chunk-mb "$CHUNK_MB" --seed "$SEED" --out-dir "$RUN_DIR" \
    || { log "!!! encode $name FAILED"; FAILED+=("encode_$name"); return; }
  log "=== encode $name done in $((SECONDS - t0))s"
}

run_encode_valid() {
  need_data "$TS_VALID" "$OWT_VALID"
  tokenizers
  encode_one ts_valid "$TS_TOK" "$TS_VALID"
  encode_one owt_valid "$OWT_TOK" "$OWT_VALID"
}

run_encode_train() {
  need_data "$TS_TRAIN" "$OWT_TRAIN"
  tokenizers
  encode_one ts_train "$TS_TOK" "$TS_TRAIN"
  encode_one owt_train "$OWT_TOK" "$OWT_TRAIN"
}

run_smoke() {
  run_analyze --extra-docs 50 --doc-pool-mb 8 --throughput-mb 2 --top 5
  # into the run folder, so a smoke run never leaves a stray file among the real token arrays
  need_data "$TS_VALID"
  encode_one ts_valid_smoke "$TS_TOK" "$TS_VALID" "$RUN_DIR"
}

# ----------------------------------------------------------------------------- main
(( $# > 0 )) || { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 1; }
for t in "$@"; do
  case "$t" in tokenizers|smoke|analyze|encode-valid|encode-train|encode|all|report) ;;
    *) die "unknown target '$t' (tokenizers|smoke|analyze|encode-valid|encode-train|encode|all|report)" ;;
  esac
done

resolve_python
if [[ "$*" == report ]]; then
  [[ -e "$OUT_ROOT/latest" ]] || die "no $OUT_ROOT/latest to report on"
  "$PY" "$DRIVER" report --out-dir "$OUT_ROOT/latest"
  exit 0
fi

mkdir -p "$OUT_ROOT"
RUN_DIR="$OUT_ROOT/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
ln -sfn "$(basename "$RUN_DIR")" "$OUT_ROOT/latest"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

log "targets: $* | python=$PY num_procs=$NUM_PROCS chunk_mb=$CHUNK_MB data=$DATA_DIR -> $(readlink -f "$DATA_DIR")"
log "run folder: $RUN_DIR | token arrays: $TOKENIZED_DIR | git $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
{
  echo "targets=$* host=$(hostname) date=$(date -Is)"
  echo "nproc=$(nproc) cpu_quota=$(cpu_quota || true) num_procs=$NUM_PROCS chunk_mb=$CHUNK_MB"
  echo "mem_limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo n/a)"
  free -h; df -h "$(readlink -f "$DATA_DIR")" 2>/dev/null || true
} > "$RUN_DIR/env.txt"

# Tokenizers first, before any experiment: a missing one (e.g. TinyStories on a fresh container)
# is trained here, so a failure shows up at once rather than after other steps.
# (The BPE runner downloads its own training data if it is missing.)
log "=== tokenizers"
tokenizers
log "TS_TOK=$TS_TOK"
log "OWT_TOK=$OWT_TOK"

for t in "$@"; do
  case "$t" in
    tokenizers)   ;;
    smoke)        run_smoke ;;
    analyze)      run_analyze --extra-docs "$EXTRA_DOCS" --throughput-mb "$THROUGHPUT_MB" ;;
    encode-valid) run_encode_valid ;;
    encode-train) run_encode_train ;;
    encode)       run_encode_valid; run_encode_train ;;
    all)          run_analyze --extra-docs "$EXTRA_DOCS" --throughput-mb "$THROUGHPUT_MB"
                  run_encode_valid; run_encode_train ;;
    report)       ;;
  esac
done

"$PY" "$DRIVER" report --out-dir "$RUN_DIR" || FAILED+=(report)
log "tokenizers used:TS_TOK=${TS_TOK:-n/a} OWT_TOK=${OWT_TOK:-n/a}"
if (( ${#FAILED[@]} )); then log "FAILED: ${FAILED[*]} (see $RUN_DIR/run.log)"; exit 1; fi
log "all done; report: $RUN_DIR/report.md"
