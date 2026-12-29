"""Training loop used for every model.

Pretrained models: stage A trains the new head with a frozen backbone, stage B
fine-tunes everything with a 10x lower learning rate for the pretrained part.
The custom CNN has no pretrained part, so it trains fully from the first epoch.
"""
from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from src.data import make_loader
from src.models import build_model, head_of, is_pretrained_architecture, set_backbone_trainable
from src.utils import (UserError, fingerprint, load_json, log, save_json, save_torch,
                       seed_everything)


# ---------------------------------------------------------------- loss
# Part of the settings fingerprint, so models trained with different versions are never mixed.
# 1: nn.CrossEntropyLoss(weight, label_smoothing). It also multiplies the smoothing part by the
#    class weights, which pushed every nv image to 21% df and 17% vasc.
# 2: SmoothedCrossEntropy below.
LOSS_VERSION = 2


def class_weights(labels: np.ndarray, num_classes: int, power: float = 1.0) -> torch.Tensor:
    """(n / (k * count)) ** power, scaled so the average training image has weight 1."""
    counts = np.bincount(labels, minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training image")
    weights = (len(labels) / (num_classes * counts)) ** power
    weights /= weights[labels].mean()
    return torch.tensor(weights, dtype=torch.float32)


class SmoothedCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing, where the class weight only sets how much an image counts.

    The smoothed target is the same for every class: 1 - s for the true class plus s / k for each
    of the k classes. Without smoothing this equals nn.CrossEntropyLoss(weight).
    """

    def __init__(self, weight: torch.Tensor, smoothing: float) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        losses = F.cross_entropy(logits, labels, label_smoothing=self.smoothing, reduction="none")
        weight = self.weight[labels]
        return (weight * losses).sum() / weight.sum()


class FocalLoss(nn.Module):
    """Weighted focal loss: easy, already correct images count less."""

    def __init__(self, weight: torch.Tensor, gamma: float) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1).gather(1, labels[:, None])[:, 0]
        weight = self.weight[labels]
        return (-weight * (1 - log_p.exp()) ** self.gamma * log_p).sum() / weight.sum()


def make_loss(cfg: dict, train_labels: np.ndarray) -> nn.Module:
    options = cfg["training"]
    kind = options["imbalance"]
    weights = class_weights(train_labels, len(cfg["classes"]), options["class_weight_power"])
    if kind == "weighted_ce":
        return SmoothedCrossEntropy(weights, options["label_smoothing"])
    if kind == "focal":
        return FocalLoss(weights, options["focal_gamma"])
    if kind == "sampler":  # batches are already balanced, extra weights would double count
        return nn.CrossEntropyLoss(label_smoothing=options["label_smoothing"])
    raise ValueError(f"training.imbalance must be weighted_ce, focal or sampler, not {kind}")


# ---------------------------------------------------------------- learning rate
def lr_factor(step: int, steps_per_epoch: int, options: dict, start_epoch: int) -> float:
    """Linear warmup from start_epoch, multiplied by a cosine over the full run.

    It depends only on the step number, so a resumed run continues exactly.
    """
    start = start_epoch * steps_per_epoch
    if step < start:
        return 0.0
    warmup = min(1.0, (step - start + 1) / max(1, options["warmup_epochs"] * steps_per_epoch))
    progress = min(1.0, step / max(1, options["epochs"] * steps_per_epoch))
    floor = options["min_lr_factor"]
    return warmup * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model: nn.Module, name: str, options: dict, head_epochs: int) -> torch.optim.AdamW:
    """New layers and pretrained layers get separate learning rates.

    BatchNorm and bias parameters are excluded from weight decay.
    """
    all_new = not is_pretrained_architecture(name)
    head_ids = {id(p) for p in head_of(model, name).parameters()}
    groups = []
    for is_new in (True, False):
        for decay in (True, False):
            params = [p for p in model.parameters()
                      if (all_new or id(p) in head_ids) == is_new and (p.ndim > 1) == decay]
            if params:
                groups.append({
                    "params": params,
                    "weight_decay": options["weight_decay"] if decay else 0.0,
                    "base_lr": options["lr"] * (1.0 if is_new else options["backbone_lr_factor"]),
                    "start_epoch": 0 if is_new else head_epochs,
                })
    return torch.optim.AdamW(groups, lr=options["lr"])


# ---------------------------------------------------------------- epochs
def train_epoch(model, loader, loss_fn, optimizer, scaler, device, options, epoch, frozen,
                name) -> tuple[float, float]:
    model.train()
    if frozen:  # keep the BatchNorm statistics of the frozen backbone unchanged
        model.eval()
        head_of(model, name).train()
    use_amp = scaler.is_enabled()
    total, correct, seen = 0.0, 0, 0
    for i, (images, labels) in enumerate(tqdm(loader, leave=False, disable=None,
                                              desc=f"{name} epoch {epoch + 1}")):
        step = epoch * len(loader) + i
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(step, len(loader), options,
                                                       group["start_epoch"])
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(images)
        loss = loss_fn(logits.float(), labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"The loss became {loss.item()}. Try a lower training.lr.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                 options["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total / seen, correct / seen


@torch.inference_mode()
def predict_logits(model: nn.Module, loader, device: torch.device,
                   tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Logits and labels for a whole split.

    tta=True averages the 8 flips and 90-degree rotations of each image. A skin
    lesion has no "up", so all 8 views are equally valid.
    """
    model.eval()
    outputs, targets = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            if tta:
                views = [torch.rot90(v, k, (2, 3)) for v in (images, images.flip(3))
                         for k in range(4)]
                logits = torch.stack([model(view).float() for view in views]).mean(0)
            else:
                logits = model(images)
        outputs.append(logits.float().cpu())
        targets.append(labels)
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


# ---------------------------------------------------------------- one full training run
def training_fingerprint(cfg: dict, data_id: str, pretrained: bool) -> str:
    """Two models are comparable only if this value is identical."""
    ignored = ("num_workers", "amp", "epochs_cpu")
    options = {k: v for k, v in cfg["training"].items() if k not in ignored}
    return fingerprint(cfg["seed"], cfg["classes"], cfg["data"]["cache_size"],
                       cfg["data"]["image_size"], cfg["augmentation"], options, data_id, pretrained,
                       LOSS_VERSION)


def copy_run(source: Path, target: Path) -> None:
    """Copy a checkpoint folder, for example to Google Drive."""
    target.mkdir(parents=True, exist_ok=True)
    names = {path.name for path in source.iterdir() if not path.name.endswith(".tmp")}
    for name in names:
        temporary = target / (name + ".tmp")
        shutil.copyfile(source / name, temporary)
        temporary.replace(target / name)
    for path in target.iterdir():
        if path.name not in names:
            path.unlink()


def train_model(name: str, cfg: dict, frames: dict[str, pd.DataFrame], cache_dir: Path,
                run_dir: Path, device: torch.device, data_id: str, pretrained: bool = True,
                restart: bool = False, backup_dir: Path | None = None,
                backup_every: int = 5) -> dict:
    """Train one model, or resume it, or skip it if it already finished.

    run_dir receives best.pt (best validation macro-F1), history.csv, run.json
    and, while training is in progress, last.pt.
    """
    options = cfg["training"]
    identity = training_fingerprint(cfg, data_id, pretrained)
    if restart:
        shutil.rmtree(run_dir, ignore_errors=True)
    elif backup_dir and backup_dir.exists() and not (run_dir / "run.json").exists():
        log.info("%s: restoring checkpoint from %s", name, backup_dir)
        copy_run(backup_dir, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    info_path, last_path, best_path = (run_dir / f for f in ("run.json", "last.pt", "best.pt"))

    if info_path.exists():
        info = load_json(info_path)
        if info["fingerprint"] != identity:
            raise UserError(
                f"{run_dir} was trained with different settings or an older version of the code. "
                "Use --restart to train it again, or undo the change in the config. Mixing "
                "settings would make the comparison unfair.")
        if info["finished"]:
            log.info("%s: already trained, skipping", name)
            return info

    seed_everything(cfg["seed"])
    model = build_model(name, len(cfg["classes"]), pretrained=pretrained and not last_path.exists(),
                        head_dropout=options["head_dropout"]).to(device)
    head_epochs = options["head_epochs"] if is_pretrained_architecture(name) else 0
    optimizer = make_optimizer(model, name, options, head_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=options["amp"] and device.type == "cuda")
    loss_fn = make_loss(cfg, frames["train"]["label"].to_numpy()).to(device)
    train_loader = make_loader(frames["train"], cfg, cache_dir, device, train=True)
    val_loader = make_loader(frames["val"], cfg, cache_dir, device, train=False)
    melanoma = cfg["classes"].index("mel")

    history: list[dict] = []
    best_f1, best_epoch, first_epoch = -1.0, 0, 0
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best_f1, best_epoch = state["history"], state["best_f1"], state["best_epoch"]
        first_epoch = len(history)
        log.info("%s: resuming after epoch %d", name, first_epoch)

    def write_info(finished: bool) -> dict:
        best = history[best_epoch - 1]
        info = {
            "model": name, "fingerprint": identity, "finished": finished,
            "pretrained": pretrained and is_pretrained_architecture(name),
            "epochs_run": len(history), "best_epoch": best_epoch,
            "val_macro_f1": best["val_macro_f1"],
            "training_minutes": sum(row["seconds"] for row in history) / 60,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
            "torch": torch.__version__, "loss_version": LOSS_VERSION,
            "config": {key: cfg[key] for key in ("seed", "data", "augmentation", "training")},
        }
        save_json(info_path, info)
        return info

    for epoch in range(first_epoch, options["epochs"]):
        if epoch + 1 - best_epoch > options["patience"] and best_epoch:
            break  # early stopping, also reached when resuming a run that had just stopped
        started = time.perf_counter()
        seed_everything(cfg["seed"] + epoch)  # same random numbers after a resume
        frozen = epoch < head_epochs
        set_backbone_trainable(model, name, not frozen)
        train_loss, train_accuracy = train_epoch(model, train_loader, loss_fn, optimizer, scaler,
                                                 device, options, epoch, frozen, name)
        logits, labels = predict_logits(model, val_loader, device)
        predicted = logits.argmax(1)
        with torch.no_grad():
            val_loss = loss_fn(torch.from_numpy(logits).to(device),
                               torch.from_numpy(labels).to(device)).item()
        row = {
            "epoch": epoch + 1, "stage": "head" if frozen else "full",
            "train_loss": train_loss, "val_loss": val_loss,
            "train_accuracy": train_accuracy, "val_accuracy": accuracy_score(labels, predicted),
            "val_macro_f1": f1_score(labels, predicted, average="macro", zero_division=0,
                                     labels=range(len(cfg["classes"]))),
            "val_melanoma_recall": recall_score(labels == melanoma, predicted == melanoma,
                                                zero_division=0),
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        improved = row["val_macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch = row["val_macro_f1"], epoch + 1
            save_torch(best_path, {"model": model.state_dict(), "arch": name, "epoch": epoch + 1})
        save_torch(last_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "history": history,
            "best_f1": best_f1, "best_epoch": best_epoch,
        })
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        write_info(finished=False)
        log.info("%s %2d/%d %s | loss %.3f val %.3f | val acc %.3f F1 %.3f mel recall %.3f | %.0fs%s",
                 name, epoch + 1, options["epochs"], row["stage"], train_loss, val_loss,
                 row["val_accuracy"], row["val_macro_f1"], row["val_melanoma_recall"],
                 row["seconds"], " *" if improved else "")
        if backup_dir and (epoch + 1) % backup_every == 0:
            copy_run(run_dir, backup_dir)

    info = write_info(finished=True)
    last_path.unlink(missing_ok=True)  # only needed for resuming, and it is large
    if backup_dir:
        copy_run(run_dir, backup_dir)
    log.info("%s: finished after %d epochs, best epoch %d, val macro-F1 %.3f",
             name, len(history), best_epoch, best_f1)
    return info
