"""Train a Transformer LM. Run from the repo root: uv run python -m train.train --train-data ... --val-data ... --out-dir ..."""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from model.modules import Transformer
from train.checkpoint import load_checkpoint, save_checkpoint
from train.data import get_batch, load_tokens
from train.loss import cross_entropy
from train.optimizer import AdamW, clip_gradients, lr_cosine_schedule


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_argument
    # data and output
    a("--train-data", required=True, help="uint16 token .npy (memory-mapped)")
    a("--val-data", required=True, help="uint16 token .npy (memory-mapped)")
    a("--out-dir", required=True, help="gets config.json, log.jsonl and ckpt.pt")
    a("--resume", help="checkpoint to resume from")
    # model (defaults: the handout's TinyStories model)
    a("--vocab-size", type=int, default=10_000)
    a("--context-length", type=int, default=256)
    a("--d-model", type=int, default=512)
    a("--num-layers", type=int, default=4)
    a("--num-heads", type=int, default=16)
    a("--d-ff", type=int, default=1344)
    a("--rope-theta", type=float, default=10_000.0)
    # optimization
    a("--batch-size", type=int, default=32)
    a("--max-iters", type=int, default=5000)
    a("--lr-max", type=float, default=1e-3)
    a("--lr-min", type=float, default=1e-4)
    a("--warmup-iters", type=int, default=200)
    a("--weight-decay", type=float, default=0.1)
    a("--beta1", type=float, default=0.9)
    a("--beta2", type=float, default=0.95)
    a("--eps", type=float, default=1e-8)
    a("--grad-clip", type=float, default=1.0)
    # logging and checkpoints
    a("--log-every", type=int, default=10)
    a("--eval-every", type=int, default=200)
    a("--eval-iters", type=int, default=20, help="batches averaged per validation estimate")
    a("--ckpt-every", type=int, default=1000)
    a("--run-name", help="name in the experiment log and W&B (default: the out-dir folder name)")
    a("--wandb-project", help="also log to this Weights & Biases project")
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a("--precision", choices=["fp32", "tf32", "bf16"], default="bf16",
      help="fp32: plain float32 matmuls; tf32: float32 matmuls on TF32 tensor cores (CUDA only); "
           "bf16: forward + loss under bfloat16 autocast (plus TF32), weights/grads/optimizer stay float32")
    a("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def autocast(args: argparse.Namespace):
    """bfloat16 autocast for --precision bf16, a no-op otherwise. bf16 keeps float32's exponent range, so no GradScaler."""
    return torch.autocast(device_type=args.device.split(":")[0], dtype=torch.bfloat16, enabled=args.precision == "bf16")


def evaluate(model: torch.nn.Module, data: np.ndarray, args: argparse.Namespace) -> float:
    model.eval()
    losses = []
    for _ in range(args.eval_iters):
        x, y = get_batch(data, args.batch_size, args.context_length, args.device)
        with autocast(args):
            losses.append(cross_entropy(model(x), y).item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    args = parse_args()
    # Eval and checkpointing sync the GPU; between log points, queued training work would be timed as eval.
    assert args.eval_every % args.log_every == 0 and args.ckpt_every % args.log_every == 0, \
        "--eval-every and --ckpt-every must be multiples of --log-every"
    torch.manual_seed(args.seed)
    if args.precision != "fp32" and args.device.startswith("cuda"):  # the handout warns against TF32 on mps
        torch.set_float32_matmul_precision("high")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_data, val_data = load_tokens(args.train_data), load_tokens(args.val_data)
    model = Transformer(args.vocab_size, args.context_length, args.num_layers, args.d_model,
                        args.num_heads, args.d_ff, args.rope_theta, device=args.device)
    opt = AdamW(model.parameters(), lr=args.lr_max, weight_decay=args.weight_decay,
                betas=(args.beta1, args.beta2), eps=args.eps)
    start = load_checkpoint(args.resume, model, opt) if args.resume else 0
    np.random.seed(args.seed + start)  # get_batch samples with np.random; a resumed run draws new batches

    # Everything needed to reproduce / compare the run, next to its log.
    meta = {
        "run_name": args.run_name or out.name,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "device_name": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
        "num_params": sum(p.numel() for p in model.parameters()),
        "tokens_per_step": args.batch_size * args.context_length,
    }
    (out / "config.json").write_text(json.dumps({**vars(args), **meta}, indent=2))

    run = None
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=meta["run_name"], config={**vars(args), **meta})

    # train_time: seconds spent in training steps only (no eval / checkpoint), carried over on --resume.
    log_path = out / "log.jsonl"
    train_time = 0.0
    if args.resume and log_path.exists():
        prev = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        train_time = max((r["train_time"] for r in prev if r["iter"] <= start), default=0.0)
    log_file = open(log_path, "a")
    t0 = time.time()

    def log(**rec) -> None:
        rec |= {"tokens": rec["iter"] * meta["tokens_per_step"], "train_time": round(train_time, 2),
                "wall_time": round(time.time() - t0, 2)}
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()
        if run:
            run.log(rec, step=rec["iter"])

    for it in range(start, args.max_iters):
        t_step = time.time()
        lr = lr_cosine_schedule(it, args.lr_max, args.lr_min, args.warmup_iters, args.max_iters)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        with autocast(args):  # forward + loss only; backward and the optimizer step run outside
            loss = cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradients(model.parameters(), args.grad_clip)
        opt.step()

        step = it + 1  # iterations completed
        last = step == args.max_iters
        if step % args.log_every == 0 or last:
            train_loss = loss.item()  # waits for the GPU, so train_time is accurate at every log point
            train_time += time.time() - t_step
            log(iter=step, train_loss=train_loss, lr=lr)
            # Diverged: NaN/inf, or after warmup worse than guessing uniformly over the vocabulary.
            if not math.isfinite(train_loss) or (step > args.warmup_iters and train_loss > math.log(args.vocab_size) + 1):
                log(iter=step, diverged=True)
                break
        else:
            train_time += time.time() - t_step
        if step % args.eval_every == 0 or last:
            log(iter=step, val_loss=evaluate(model, val_data, args))
        if step % args.ckpt_every == 0 or last:
            save_checkpoint(model, opt, step, out / "ckpt.pt")

    log_file.close()
    if run:
        run.finish()


if __name__ == "__main__":
    main()
