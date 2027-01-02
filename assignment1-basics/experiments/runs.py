"""Compare training runs written by train/train.py (each run dir holds config.json + log.jsonl).

  uv run python experiments/runs.py table RUN_DIR...                      markdown rows for the experiment log
  uv run python experiments/runs.py plot  RUN_DIR... -o curves.png        val loss vs step and vs training time
        [--metric val_loss|train_loss] [--ymax 4]                          (needs matplotlib: uv add matplotlib)
"""
import argparse
import json
from pathlib import Path

# Categorical palette (fixed order, never cycled), text inks and grid for a white background.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def load(run_dir: str) -> tuple[dict, list[dict]]:
    d = Path(run_dir)
    cfg = json.loads((d / "config.json").read_text())
    recs = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines() if line.strip()]
    return cfg, recs


def series(recs: list[dict], metric: str, x: str) -> list[tuple[float, float]]:
    """(x, metric) points sorted by step; after a --resume the later record for a step wins."""
    pts = {r["iter"]: (r[x], r[metric]) for r in recs if metric in r}
    return [pts[k] for k in sorted(pts)]


def table(run_dirs: list[str]) -> None:
    print("| run | params | lr_max | batch | steps | tokens | train time | final val | best val | status |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in run_dirs:
        cfg, recs = load(d)
        val = [v for _, v in series(recs, "val_loss", "iter")]
        last = recs[-1] if recs else {"iter": 0, "tokens": 0, "train_time": 0}
        status = ("diverged" if any(r.get("diverged") for r in recs)
                  else "done" if last["iter"] == cfg["max_iters"] else "incomplete")
        fmt = lambda v: f"{v:.3f}" if v is not None else "–"
        print(f"| {cfg['run_name']} | {cfg['num_params'] / 1e6:.1f}M | {cfg['lr_max']:g} | {cfg['batch_size']} "
              f"| {last['iter']:,} | {last['tokens'] / 1e6:.0f}M | {last['train_time'] / 60:.1f} min "
              f"| {fmt(val[-1] if val else None)} | {fmt(min(val) if val else None)} | {status} |")


def plot(run_dirs: list[str], out: str, metric: str, ymax: float | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(run_dirs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per figure; split them into several figures")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for color, d in zip(SERIES, run_dirs):
        cfg, recs = load(d)
        for ax, x in zip(axes, ["iter", "train_time"]):
            pts = series(recs, metric, x)
            if pts:
                xs, ys = zip(*pts)
                xs = [v / 60 for v in xs] if x == "train_time" else xs
                ax.plot(xs, ys, color=color, linewidth=2, label=cfg["run_name"])
    for ax, xlabel in zip(axes, ["step", "training time (min)"]):
        ax.set_xlabel(xlabel, color=TEXT_2)
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=TEXT_2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel(metric.replace("_", " "), color=TEXT_2)
    if ymax is not None:
        axes[0].set_ylim(top=ymax)
    axes[1].legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["table", "plot"])
    p.add_argument("runs", nargs="+", help="run directories (train.py --out-dir)")
    p.add_argument("-o", "--out", default="curves.png")
    p.add_argument("--metric", default="val_loss", choices=["val_loss", "train_loss"])
    p.add_argument("--ymax", type=float, help="clip the y axis, e.g. to keep a diverged run from squashing the rest")
    args = p.parse_args()
    table(args.runs) if args.command == "table" else plot(args.runs, args.out, args.metric, args.ymax)


if __name__ == "__main__":
    main()
