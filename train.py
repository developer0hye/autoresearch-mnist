"""
Autoresearch training script (MNIST). Single-file.
Usage: uv run train.py
"""

import os
import gc
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import TIME_BUDGET, NUM_CLASSES, make_dataloader, evaluate_accuracy

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

BATCH_SIZE = 128         # training batch size
LR = 2e-3                # learning rate
WEIGHT_DECAY = 0.0       # weight decay
WARMUP_RATIO = 0.05      # fraction of time budget for LR warmup
WARMDOWN_RATIO = 0.3     # fraction of time budget for LR warmdown
FINAL_LR_FRAC = 0.0      # final LR as fraction of initial

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 28->14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 14->7
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 7->3
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed(42)
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

model = Net().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}")

train_loader = make_dataloader("train", BATCH_SIZE)
images, labels, epoch = next(train_loader)  # prefetch first batch

print(f"Time budget: {TIME_BUDGET}s")

# Schedule (based on progress = training_time / TIME_BUDGET)

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    else:
        # Cosine annealing after warmup
        cosine_progress = (progress - WARMUP_RATIO) / (1.0 - WARMUP_RATIO)
        return FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * cosine_progress))

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
total_training_time = 0
step = 0
smooth_train_loss = 0

model.train()
while True:
    t0 = time.time()

    images, labels = images.to(device), labels.to(device)
    # Random shift augmentation: pad and crop
    pad = 2
    images = F.pad(images, [pad]*4, mode='reflect')
    oh = torch.randint(0, 2*pad+1, (1,)).item()
    ow = torch.randint(0, 2*pad+1, (1,)).item()
    images = images[:, :, oh:oh+28, ow:ow+28]

    # Cutout augmentation: mask two random 5x5 patches
    for _ in range(2):
        cutout_size = 5
        cx = torch.randint(0, 28, (1,)).item()
        cy = torch.randint(0, 28, (1,)).item()
        x1 = max(0, cx - cutout_size // 2)
        y1 = max(0, cy - cutout_size // 2)
        x2 = min(28, cx + cutout_size // 2 + 1)
        y2 = min(28, cy + cutout_size // 2 + 1)
        images[:, :, y1:y2, x1:x2] = 0

    optimizer.zero_grad()
    outputs = model(images)
    loss = F.cross_entropy(outputs, labels, label_smoothing=0.1)
    loss.backward()
    optimizer.step()

    train_loss_f = loss.item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t1 = time.time()
    dt = t1 - t0

    if step > 10:
        total_training_time += dt

    # LR schedule
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    for pg in optimizer.param_groups:
        pg["lr"] = LR * lrm

    # Prefetch next batch
    images, labels, epoch = next(train_loader)

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
    pct_done = 100 * progress
    remaining = max(0, TIME_BUDGET - total_training_time)

    if step % 100 == 0:
        print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | epoch: {epoch} | remaining: {remaining:.0f}s    ", end="", flush=True)

    # Fast fail: abort if loss is exploding
    if train_loss_f > 100:
        print("FAIL")
        exit(1)

    step += 1

    # Time's up — but only stop after warmup steps so we don't count startup overhead
    if step > 10 and total_training_time >= TIME_BUDGET:
        break

print()  # newline after \r training log

# ---------------------------------------------------------------------------
# Final evaluation
# ---------------------------------------------------------------------------

model.eval()
val_accuracy = evaluate_accuracy(model, device)

# Final summary
t_end = time.time()
if device.type == "cuda":
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
elif device.type == "mps":
    peak_vram_mb = torch.mps.driver_allocated_memory() / 1024 / 1024
else:
    peak_vram_mb = 0

print("---")
print(f"val_accuracy:     {val_accuracy:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_epochs:       {epoch}")
print(f"num_steps:        {step}")
print(f"num_params:       {num_params}")
