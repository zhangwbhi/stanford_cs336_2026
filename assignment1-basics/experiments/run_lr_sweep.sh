#!/usr/bin/env bash
# Learning-rate sweep on TinyStories (handout section 7.2, `learning_rate`). Intended for one autoDL GPU.
#
# Usage (from anywhere; paths are resolved relative to assignment1-basics/):
#   bash experiments/run_lr_sweep.sh
#   LRS="1e-3 2e-3 3e-3" SWEEP=lr_fine bash experiments/run_lr_sweep.sh     # a refinement round
# Long sweeps: run inside tmux/screen, or
#   nohup bash experiments/run_lr_sweep.sh > lr_sweep.nohup.log 2>&1 &
#
# Runs one training run per learning rate, one after another, each in $OUT_ROOT/$SWEEP/lr_<lr>/
# (config.json, log.jsonl, ckpt.pt, stdout.log). Re-launching the same sweep skips finished or
# diverged runs and resumes interrupted ones from their checkpoint, so it survives an instance restart.
# While it runs, $OUT_ROOT/$SWEEP/curves.png is redrawn every minute (open it in JupyterLab);
# at the end, table.md holds the rows for experiments/reports/experiment_log.md.
#
# Model: the handout's TinyStories base model (17M non-embedding params). Tokens per run:
# BATCH x STEPS x 256 = 327,680,000 by default (128 x 10,000 x 256), as the handout asks.
#
# Environment knobs (all optional):
#   LRS="3e-4 6e-4 1e-3 2e-3 3e-3 6e-3 1e-2 3e-2"   peak learning rates; at most 8 per sweep (one figure).
#                          The top ones are meant to diverge, for part (b).
#   SWEEP=lr_sweep         sweep folder name (re-use it to resume, change it for a new round)
#   BATCH=128              batch size
#   TOKENS=327680000       tokens per run; STEPS = TOKENS / (BATCH * 256)
#   WARMUP_FRAC=0.05       warmup steps as a fraction of STEPS
#   LR_MIN_RATIO=0.1       cosine floor = peak lr x this
#   WEIGHT_DECAY=0.1  BETA1=0.9  BETA2=0.95  GRAD_CLIP=1.0
#   PRECISION=bf16         fp32 | tf32 | bf16
#   EVAL_EVERY=250  EVAL_ITERS=50  LOG_EVERY=50  CKPT_EVERY=1000
#   TOKENIZED_DIR=data/tokenized   expects ts_train.npy and ts_valid.npy
#                                  (made by: bash experiments/run_tokenizer_experiments.sh encode)
#   OUT_ROOT=experiments/outputs
#   WANDB_PROJECT=         also log to W&B (set WANDB_MODE=offline if wandb.ai is unreachable)
#   SEED=0
#   PY=/path/to/python     default: .venv/bin/python (after `uv sync`), else python3

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

LRS="${LRS:-3e-4 6e-4 1e-3 2e-3 3e-3 6e-3 1e-2 3e-2}"
SWEEP="${SWEEP:-lr_sweep}"
BATCH="${BATCH:-128}"
CONTEXT=256
TOKENS="${TOKENS:-327680000}"
STEPS=$(( TOKENS / (BATCH * CONTEXT) ))
WARMUP_FRAC="${WARMUP_FRAC:-0.05}"
WARMUP=$(awk -v s="$STEPS" -v f="$WARMUP_FRAC" 'BEGIN { printf "%d", s * f }')
LR_MIN_RATIO="${LR_MIN_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
BETA1="${BETA1:-0.9}"
BETA2="${BETA2:-0.95}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
PRECISION="${PRECISION:-bf16}"
EVAL_EVERY="${EVAL_EVERY:-250}"
EVAL_ITERS="${EVAL_ITERS:-50}"
LOG_EVERY="${LOG_EVERY:-50}"
CKPT_EVERY="${CKPT_EVERY:-1000}"
TOKENIZED_DIR="${TOKENIZED_DIR:-data/tokenized}"
OUT_ROOT="${OUT_ROOT:-experiments/outputs}"
SEED="${SEED:-0}"
SWEEP_DIR="$OUT_ROOT/$SWEEP"
TRAIN="$TOKENIZED_DIR/ts_train.npy"
VAL="$TOKENIZED_DIR/ts_valid.npy"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ----------------------------------------------------------------------------- checks
if [[ -z "${PY:-}" ]]; then
  if [[ ! -x .venv/bin/python ]] && command -v uv >/dev/null 2>&1; then log "creating .venv with uv sync"; uv sync -q; fi
  if [[ -x .venv/bin/python ]]; then PY="$REPO/.venv/bin/python"; else PY="$(command -v python3)"; fi
fi
"$PY" -c "import torch, einx, matplotlib; assert torch.cuda.is_available(), 'no CUDA GPU visible'" \
  || die "$PY cannot import torch/einx/matplotlib or sees no GPU. Run 'uv sync' first."
for f in "$TRAIN" "$VAL"; do
  [[ -s "$f" ]] || die "$f missing. Make it with: bash experiments/run_tokenizer_experiments.sh encode"
done
(( $(wc -w <<< "$LRS") <= 8 )) || die "at most 8 learning rates per sweep (one figure); split into SWEEP rounds"
(( STEPS % LOG_EVERY == 0 )) || die "STEPS=$STEPS is not a multiple of LOG_EVERY=$LOG_EVERY"

mkdir -p "$SWEEP_DIR"
log "sweep $SWEEP_DIR | lrs: $LRS | batch $BATCH x $STEPS steps x $CONTEXT = $(( BATCH * STEPS * CONTEXT )) tokens | warmup $WARMUP | $PRECISION"
log "git $(git rev-parse --short HEAD 2>/dev/null || echo n/a) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# ----------------------------------------------------------------------------- live plot
"$PY" experiments/runs.py plot "$SWEEP_DIR" -o "$SWEEP_DIR/curves.png" --ymax 6 --watch 60 \
  > "$SWEEP_DIR/watch.log" 2>&1 &
WATCH_PID=$!
trap 'kill $WATCH_PID 2>/dev/null || true' EXIT

# ----------------------------------------------------------------------------- runs
for lr in $LRS; do
  run="$SWEEP_DIR/lr_$lr"
  if [[ -f "$run/log.jsonl" ]] && grep -qE "\"iter\": $STEPS, \"val_loss\"|\"diverged\": true" "$run/log.jsonl"; then
    log "lr=$lr: already finished, skipping"
    continue
  fi
  resume=()
  if [[ -f "$run/ckpt.pt" ]]; then resume=(--resume "$run/ckpt.pt"); log "lr=$lr: resuming from $run/ckpt.pt"; fi
  lr_min=$(awk -v a="$lr" -v r="$LR_MIN_RATIO" 'BEGIN { printf "%g", a * r }')
  wandb=()
  if [[ -n "${WANDB_PROJECT:-}" ]]; then wandb=(--wandb-project "$WANDB_PROJECT"); fi

  log "lr=$lr (min $lr_min): start"
  mkdir -p "$run"
  # A failed run (crash, OOM) is logged and the sweep moves on to the next learning rate.
  if "$PY" -m train.train \
      --train-data "$TRAIN" --val-data "$VAL" --out-dir "$run" --run-name "lr=$lr" "${resume[@]}" "${wandb[@]}" \
      --vocab-size 10000 --context-length "$CONTEXT" --d-model 512 --num-layers 4 --num-heads 16 --d-ff 1344 \
      --rope-theta 10000 --batch-size "$BATCH" --max-iters "$STEPS" \
      --lr-max "$lr" --lr-min "$lr_min" --warmup-iters "$WARMUP" \
      --weight-decay "$WEIGHT_DECAY" --beta1 "$BETA1" --beta2 "$BETA2" --grad-clip "$GRAD_CLIP" \
      --precision "$PRECISION" --log-every "$LOG_EVERY" --eval-every "$EVAL_EVERY" \
      --eval-iters "$EVAL_ITERS" --ckpt-every "$CKPT_EVERY" --seed "$SEED" \
      >> "$run/stdout.log" 2>&1; then
    if grep -q '"diverged": true' "$run/log.jsonl"; then
      log "lr=$lr: DIVERGED, stopped at $(grep '"diverged": true' "$run/log.jsonl" | tail -1 | cut -d, -f1)"
    else
      log "lr=$lr: done | $(grep val_loss "$run/log.jsonl" | tail -1 | cut -c1-60)"
    fi
  else
    log "lr=$lr: FAILED (exit $?), see $run/stdout.log"
  fi
done

# ----------------------------------------------------------------------------- summary
"$PY" experiments/runs.py plot "$SWEEP_DIR" -o "$SWEEP_DIR/curves.png" --ymax 6
"$PY" experiments/runs.py table "$SWEEP_DIR" | tee "$SWEEP_DIR/table.md"
log "finished: $SWEEP_DIR/{curves.png,table.md}"
