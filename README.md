# autoresearch

MNIST edition: autonomous neural network research on the classic handwritten digit recognition task.

![progress](progress.png)

*10 experiments, 5 kept improvements, baseline 99.25% → 99.71% val_accuracy. The agent added batch normalization, deepened the architecture, tuned the learning rate schedule, and discovered cutout augmentation — all on its own while I was grabbing coffee. Based on [karpathy/autoresearch](https://github.com/karpathy/autoresearch).*

The idea: give an AI agent a small but real training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model.

> **Note:** The current `train.py` already reflects the results of an autoresearch run (batch normalization, deeper architecture, cutout augmentation, etc.). To see the original baseline code before any agent modifications, check out commit [`50e532d`](../../commit/50e532d).

## How it works

The repo has three files that matter:

- **`prepare.py`** — fixed constants, one-time data prep (downloads MNIST), and runtime utilities (dataloader, evaluation). Not modified.
- **`train.py`** — the single file the agent edits. Contains the model, optimizer, and training loop. Everything is fair game: architecture, hyperparameters, optimizer, batch size, data augmentation, etc. **This file is edited and iterated on by the agent**.
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human**.

By design, training runs for a **fixed 5-minute time budget** (wall clock, excluding startup), regardless of the details of your compute. The metric is **val_accuracy** (test set accuracy) — higher is better.

## Quick start

**Requirements:** Python 3.10+, [uv](https://docs.astral.sh/uv/). GPU optional (CUDA supported, CPU works too).

```bash
# 1. Install uv project manager (if you don't already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download MNIST dataset (one-time, ~10 seconds)
uv run prepare.py

# 4. Manually run a single training experiment (~5 min)
uv run train.py
```

If the above commands all work ok, your setup is working and you can go into autonomous research mode.

## Running the agent

```bash
claude --dangerously-skip-permissions
```

Then just say:

```
go
```

The agent will create a branch, run the baseline, and enter an infinite experiment loop. You can leave it running overnight (~12 experiments/hour, ~100 while you sleep).

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — model, optimizer, training loop (agent modifies this)
program.md      — agent instructions
pyproject.toml  — dependencies
```

## Design choices

- **Single file to modify.** The agent only touches `train.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 5 minutes, regardless of your specific platform. This means you can expect approx 12 experiments/hour and approx 100 experiments while you sleep. This makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc).
- **Self-contained.** No external dependencies beyond PyTorch and torchvision. No distributed training, no complex configs. One device, one file, one metric.

## License

MIT
