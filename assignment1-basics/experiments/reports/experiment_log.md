# Experiment log

Deliverable: `experiment_log` (handout section 7.1). This file is the log of everything tried in section 7. Add a row and a note for every run, including failed and diverged ones.

## Logging infrastructure

**`train/train.py`** writes one folder per run (`--out-dir`):

| file | contents |
|---|---|
| `config.json` | every flag, plus run name, start time, git commit, GPU name, parameter count and tokens per step |
| `log.jsonl` | one JSON record per log point: `iter`, `tokens`, `train_time`, `wall_time`, and either `train_loss` + `lr` or `val_loss` |
| `ckpt.pt` | the latest checkpoint |

- **`train_time`** counts only training steps. Evaluation and checkpointing are excluded, so runs with different eval settings compare fairly. `wall_time` includes everything. After `--resume`, `train_time` continues from where the run stopped.
- **`val_loss`** is the mean of `--eval-iters` random validation batches.
- **Divergence:** a non-finite training loss logs `diverged: true` and stops the run.
- **W&B:** `--wandb-project` sends the same records to Weights & Biases, with the step as the x axis.

**`experiments/runs.py`** compares runs:
- `table RUN...` prints the rows for the table below.
- `plot RUN... -o fig.png` draws loss against steps and against training time, side by side. Add `--ymax` to stop a diverged run from squashing the rest.
- `plot SWEEP_DIR -o fig.png --watch 60` redraws the figure every 60 s while a sweep runs, and picks up runs that start later. Open the PNG in JupyterLab and refresh it to see live curves.
- A `RUN` argument can be one run folder, or a sweep folder whose subfolders are runs.

## Runs

Fill this table from `uv run python experiments/runs.py table <run dirs>`.

| run | params | lr_max | batch | steps | tokens | train time | final val | best val | status |
|---|---|---|---|---|---|---|---|---|---|

## Notes

One entry per experiment, newest last: what was changed and why, the runs involved, the figure, and the result.

<!--
### YYYY-MM-DD: <experiment>
- Question:
- Change from baseline:
- Runs:
- Figure: experiments/reports/figures/<name>.png
- Result:
-->
