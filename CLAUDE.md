# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Autoresearch (MNIST edition) is an autonomous AI research framework. An LLM agent iteratively modifies a neural network training script, runs 5-minute experiments on MNIST classification, evaluates results, and keeps or discards changes — all without human intervention. The human programs research strategy via `program.md`.

## Commands

```bash
# Install dependencies
uv sync

# One-time data prep (~10 seconds): downloads MNIST dataset
uv run prepare.py

# Run a single training experiment (~5 min, fixed time budget)
uv run train.py

# Run experiment with output captured (standard agent workflow)
uv run train.py > run.log 2>&1

# Extract key metrics from a run
grep "^val_accuracy:\|^peak_vram_mb:" run.log
```

There are no tests or linting configured for this project.

## Docker (GPU environment)

If Docker is available, experiments can be run inside a container. Requires an NVIDIA GPU with `nvidia-container-toolkit` installed on the host.

```bash
# Build image (includes MNIST dataset download)
docker build -t autoresearch-mnist .

# Run training with GPU
docker run --rm --gpus all autoresearch-mnist

# Capture logs
docker run --rm --gpus all autoresearch-mnist uv run train.py > run.log 2>&1

# Interactive shell (for debugging)
docker run --rm --gpus all -it autoresearch-mnist bash

# Mount local train.py into container (agent workflow)
docker run --rm --gpus all -v $(pwd)/train.py:/workspace/train.py autoresearch-mnist
```

Agent workflow with Docker:
1. Edit `train.py` locally.
2. Volume-mount (`-v`) the modified `train.py` into the container and run.
3. Evaluate results and decide keep/discard.

This avoids rebuilding the image on each iteration — only local file changes are needed for repeated experiments.

## Architecture

Only three files matter:

- **`prepare.py`** — READ-ONLY. Fixed constants (`TIME_BUDGET=300s`, `NUM_CLASSES=10`, `IMG_SIZE=28`, normalization constants), MNIST download, infinite dataloader (`make_dataloader`), and evaluation (`evaluate_accuracy`). Cached data lives in `~/.cache/autoresearch/mnist/`.
- **`train.py`** — AGENT-MODIFIABLE. The only file the agent edits. Contains:
  - Baseline CNN model (2 conv layers + 2 FC layers)
  - Adam optimizer
  - Training loop with time-based stopping
  - All hyperparameters at top of file (batch size, learning rate, weight decay)
- **`program.md`** — HUMAN-MODIFIABLE. Agent instructions: setup, experimentation loop, output format, constraints.

## Key Constraints

- **Only modify `train.py`** — never modify `prepare.py` or install new packages.
- **Model contract**: Must accept `[B, 1, 28, 28]` input and return `[B, 10]` logits.
- **Metric**: `val_accuracy` (test set accuracy) — higher is better.
- **Time budget**: Training always runs exactly 5 minutes (wall clock, excluding startup).
- **VRAM**: Soft constraint. Some increase acceptable for meaningful gains.
- **Simplicity criterion**: All else equal, simpler code wins. Removing code for equal results is a great outcome.

## Agent Workflow

1. Create branch `autoresearch/<tag>` from master
2. Read `README.md`, `prepare.py`, `train.py` for full context
3. Run baseline first, initialize `results.tsv` (tab-separated, NOT committed)
4. Loop forever: modify `train.py` -> commit -> run -> evaluate -> keep (if accuracy improved) or `git reset --hard` (if not)
5. Log each experiment to `results.tsv` with columns: `commit | val_accuracy | memory_gb | status | description`

## Results Format

The training script prints a summary block with metrics like `val_accuracy`, `peak_vram_mb`, `num_epochs`, etc. Status values in results.tsv: `keep`, `discard`, or `crash`. Use `0.000000` for val_accuracy and `0.0` for memory on crashes.

## Agent behavior

When the user says "go", execute the full program.md workflow (setup → baseline → experiment loop) without stopping for confirmation. Never pause to ask "should I continue?" — run autonomously until manually interrupted.

## Files in .gitignore

`results.tsv`, `results/`, `queue/`, `dev/`, `.venv`, `worktrees/` are all gitignored. Do not commit these.
