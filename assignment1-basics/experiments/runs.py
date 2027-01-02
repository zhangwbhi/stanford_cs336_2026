"""Compare training runs written by train/train.py (each run dir holds config.json + log.jsonl).

Each RUN argument is a run dir, or a sweep dir whose subfolders are run dirs.

  uv run python experiments/runs.py table RUN...                      markdown rows for the experiment log
  uv run python experiments/runs.py plot  RUN... -o curves.png        val loss vs step and vs training time
        [--metric val_loss|train_loss] [--ymax 4] [--watch 60]       --watch: redraw every 60 s until Ctrl-C
"""
import argparse
import json
import os
import time
from pathlib import Path

# Categorical palette (fixed order, never cycled), text inks and grid for a white background.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def find_runs(paths: list[str]) -> list[Path]:
    """Run dirs among paths: a path with config.json is a run, otherwise its subfolders that have one are."""
    runs = []
    for p in map(Path, paths):
        runs += [p] if (p / "config.json").exists() else sorted(d for d in p.iterdir() if (d / "config.json").exists())
    return runs


def load(run_dir: Path) -> tuple[dict, list[dict]]:
    cfg = json.loads((run_dir / "config.json").read_text())
    recs = []
    log = run_dir / "log.jsonl"
    for line in log.read_text().splitlines() if log.exists() else []:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:  # a line still being written by a live run
            pass
    return cfg, recs


def series(recs: list[dict], metric: str, x: str) -> list[tuple[float, float]]:
    """(x, metric) points sorted by step; after a --resume the later record for a step wins."""
    pts = {r["iter"]: (r[x], r[metric]) for r in recs if metric in r}
    return [pts[k] for k in sorted(pts)]


def table(runs: list[Path]) -> None:
    print("| run | params | lr_max | batch | steps | tokens | train time | final val | best val | status |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in runs:
        cfg, recs = load(d)
        val = [v for _, v in series(recs, "val_loss", "iter")]
        last = recs[-1] if recs else {"iter": 0, "tokens": 0, "train_time": 0}
        status = ("diverged" if any(r.get("diverged") for r in recs)
                  else "done" if last["iter"] == cfg["max_iters"] else "incomplete")
        fmt = lambda v: f"{v:.3f}" if v is not None else "–"
        print(f"| {cfg['run_name']} | {cfg['num_params'] / 1e6:.1f}M | {cfg['lr_max']:g} | {cfg['batch_size']} "
              f"| {last['iter']:,} | {last['tokens'] / 1e6:.0f}M | {last['train_time'] / 60:.1f} min "
              f"| {fmt(val[-1] if val else None)} | {fmt(min(val) if val else None)} | {status} |")


def plot(runs: list[Path], out: str, metric: str, ymax: float | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(runs) > len(SERIES):
        raise SystemExit(f"{len(runs)} runs, but at most {len(SERIES)} fit in one figure; plot them in groups")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for color, d in zip(SERIES, runs):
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
    if axes[1].get_lines():
        axes[1].legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    tmp = Path(out).with_suffix(".tmp" + Path(out).suffix)  # write then rename, so a viewer never sees half a file
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["table", "plot"])
    p.add_argument("runs", nargs="+", help="run dirs (train.py --out-dir) or sweep dirs containing them")
    p.add_argument("-o", "--out", default="curves.png")
    p.add_argument("--metric", default="val_loss", choices=["val_loss", "train_loss"])
    p.add_argument("--ymax", type=float, help="clip the y axis, e.g. to keep a diverged run from squashing the rest")
    p.add_argument("--watch", type=float, metavar="SECONDS", help="plot: redraw every SECONDS (picks up new runs)")
    args = p.parse_args()

    if args.command == "table":
        return table(find_runs(args.runs))
    while True:
        runs = find_runs(args.runs)  # re-scanned each time, so runs started later in a sweep appear
        plot(runs, args.out, args.metric, args.ymax)
        print(f"{time.strftime('%H:%M:%S')}  wrote {args.out} ({len(runs)} runs)", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
