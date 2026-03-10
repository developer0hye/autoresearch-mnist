"""
One-time data preparation for autoresearch experiments (MNIST).
Downloads MNIST dataset via torchvision.

Usage:
    python prepare.py

Data is stored in ~/.cache/autoresearch/.
"""

import os
import time

import torch
from torchvision import datasets

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
NUM_CLASSES = 10         # MNIST digit classes (0-9)
IMG_CHANNELS = 1         # grayscale
IMG_SIZE = 28            # 28x28 pixels

# Normalization constants (precomputed over MNIST training set)
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
DATA_DIR = os.path.join(CACHE_DIR, "mnist")

# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_data():
    """Download MNIST training and test sets via torchvision."""
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_dir = os.path.join(DATA_DIR, "MNIST", "raw")
    if os.path.isdir(raw_dir) and any(not f.endswith(".gz") for f in os.listdir(raw_dir)):
        print(f"Data: MNIST already available at {DATA_DIR}")
        return

    print("Data: downloading MNIST...")
    t0 = time.time()
    datasets.MNIST(DATA_DIR, train=True, download=True)
    datasets.MNIST(DATA_DIR, train=False, download=True)
    t1 = time.time()
    print(f"Data: downloaded in {t1 - t0:.1f}s")

# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------

_cache = {}

def _load_dataset(train=True):
    """Load MNIST into memory as normalized float32 tensors. Cached after first call."""
    key = "train" if train else "test"
    if key not in _cache:
        dataset = datasets.MNIST(DATA_DIR, train=train, download=False)
        images = dataset.data.float().unsqueeze(1) / 255.0  # [N, 1, 28, 28]
        images = (images - MNIST_MEAN[0]) / MNIST_STD[0]
        _cache[key] = (images, dataset.targets)
    return _cache[key]


def make_dataloader(split, batch_size):
    """
    Infinite dataloader for MNIST. Yields (images, labels, epoch).
    Entire dataset is pre-loaded into memory (~188MB) for zero overhead.
    Images are float32 tensors normalized to mean=0.1307, std=0.3081.
    Shape: images [B, 1, 28, 28], labels [B].
    """
    assert split in ["train", "val"]
    is_train = (split == "train")
    images, labels = _load_dataset(train=is_train)
    n = len(images)
    epoch = 1
    while True:
        if is_train:
            perm = torch.randperm(n)
            images, labels = images[perm], labels[perm]
        for i in range(0, n - batch_size + 1, batch_size):
            yield images[i:i+batch_size], labels[i:i+batch_size], epoch
        epoch += 1


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_accuracy(model, device, batch_size=1000):
    """
    Accuracy on the full MNIST test set (10,000 samples).
    Returns accuracy as a float in [0, 1]. Higher is better.
    Model must accept input of shape [B, 1, 28, 28] and return logits [B, 10].
    """
    model.eval()
    images, labels = _load_dataset(train=False)
    correct = 0
    total = 0
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i+batch_size].to(device)
        batch_labels = labels[i:i+batch_size].to(device)
        outputs = model(batch_images)
        _, predicted = outputs.max(1)
        total += batch_labels.size(0)
        correct += predicted.eq(batch_labels).sum().item()
    return correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Cache directory: {CACHE_DIR}")
    print()
    download_data()
    print()

    # Sanity check: load dataset and print stats
    train_images, train_labels = _load_dataset(train=True)
    test_images, test_labels = _load_dataset(train=False)
    print(f"Training samples: {len(train_images):,}")
    print(f"Test samples:     {len(test_images):,}")
    print(f"Image shape:      {train_images[0].shape}")
    print(f"Classes:          {NUM_CLASSES}")
    print()
    print("Done! Ready to train.")
