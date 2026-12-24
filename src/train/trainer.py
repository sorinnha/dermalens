from pathlib import Path
from typing import Dict, Iterable, Optional

import torch


def train_epoch(model, loader, criterion, optimizer, scaler, device, scheduler=None):
    import torch

    model.train()
    running_loss = 0.0
    seen = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        running_loss += loss.item() * images.size(0)
        seen += images.size(0)
    return running_loss / max(seen, 1)


@torch.inference_mode()
def evaluate_epoch(model, loader, criterion, device):
    import torch
    import numpy as np

    model.eval()
    running_loss = 0.0
    seen = 0
    all_logits = []
    all_targets = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)
        seen += images.size(0)
        all_logits.append(logits.cpu())
        all_targets.append(targets.cpu())
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    probabilities = torch.softmax(logits, dim=1).numpy()
    return running_loss / max(seen, 1), probabilities, targets.numpy()
