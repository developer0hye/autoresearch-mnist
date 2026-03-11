"""
Autoresearch training script (MNIST). Single-file.
Usage: uv run train.py
"""

import os
import gc
import time
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import TIME_BUDGET, NUM_CLASSES, make_dataloader, evaluate_accuracy

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

BATCH_SIZE = 128         # training batch size
LR = 1e-3                # learning rate
WEIGHT_DECAY = 1e-4      # weight decay
WARMUP_RATIO = 0.05      # fraction of time budget for LR warmup
WARMDOWN_RATIO = 0.3     # fraction of time budget for LR warmdown
FINAL_LR_FRAC = 0.0      # final LR as fraction of initial
CUTOUT_SIZE = 7          # cutout augmentation patch size

# ---------------------------------------------------------------------------
# Data augmentation (applied on GPU tensors)
# ---------------------------------------------------------------------------

def augment_batch(images):
    """Apply random shifts and cutout to a batch of images on GPU."""
    B, C, H, W = images.shape
    # Random shift by up to 2 pixels
    shift_h = random.randint(-2, 2)
    shift_w = random.randint(-2, 2)
    images = torch.roll(images, shifts=(shift_h, shift_w), dims=(2, 3))
    # Cutout: zero out a random square patch
    if CUTOUT_SIZE > 0:
        cy = random.randint(0, H - 1)
        cx = random.randint(0, W - 1)
        y1 = max(0, cy - CUTOUT_SIZE // 2)
        y2 = min(H, cy + CUTOUT_SIZE // 2 + 1)
        x1 = max(0, cx - CUTOUT_SIZE // 2)
        x2 = min(W, cx + CUTOUT_SIZE // 2 + 1)
        images[:, :, y1:y2, x1:x2] = 0
    return images

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),  # 128 avg + 128 max = 256
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        avg_feat = self.avg_pool(x).view(x.size(0), -1)
        max_feat = self.max_pool(x).view(x.size(0), -1)
        x = torch.cat([avg_feat, max_feat], dim=1)
        x = self.classifier(x)
        return x

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed(42)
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
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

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
    images = augment_batch(images)
    optimizer.zero_grad()
    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)
    loss.backward()
    optimizer.step()

    train_loss_f = loss.item()

    if device.type == "cuda":
        torch.cuda.synchronize()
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

class TTAWrapper(nn.Module):
    """Test-time augmentation: average predictions over shifted copies."""
    def __init__(self, model, shifts=(-1, 0, 1)):
        super().__init__()
        self.model = model
        self.shifts = shifts

    def forward(self, x):
        logits_sum = self.model(x)
        count = 1
        for sh in self.shifts:
            for sw in self.shifts:
                if sh == 0 and sw == 0:
                    continue
                shifted = torch.roll(x, shifts=(sh, sw), dims=(2, 3))
                logits_sum = logits_sum + self.model(shifted)
                count += 1
        return logits_sum / count

model.eval()
tta_model = TTAWrapper(model)
val_accuracy = evaluate_accuracy(tta_model, device)

# Final summary
t_end = time.time()
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0

print("---")
print(f"val_accuracy:     {val_accuracy:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_epochs:       {epoch}")
print(f"num_steps:        {step}")
print(f"num_params:       {num_params}")
