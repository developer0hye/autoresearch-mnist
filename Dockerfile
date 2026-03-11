# NVIDIA CUDA 12.8 base with Ubuntu 22.04
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip \
    curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Working directory
WORKDIR /workspace

# Copy dependency files first (cache layer)
COPY pyproject.toml uv.lock .python-version ./

# Install dependencies
RUN uv sync --frozen --no-dev

# Copy project files
COPY prepare.py train.py program.md CLAUDE.md ./
COPY README.md .gitignore ./

# Download MNIST dataset at build time
RUN uv run prepare.py

# Default: run training
CMD ["uv", "run", "train.py"]
