"""Metrics, bootstrap intervals, efficiency and model selection."""
from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from torch import nn


def compute_metrics(labels: np.ndarray, probs: np.ndarray,
                    classes: list[str]) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Return overall metrics, a per-class table and the confusion matrix."""
    ids = list(range(len(classes)))
    predicted = probs.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=ids, zero_division=0)
    matrix = confusion_matrix(labels, predicted, labels=ids)
    roc, pr = [], []
    for i in ids:  # one class against all others
        is_class = labels == i
        defined = is_class.any() and not is_class.all()
        roc.append(roc_auc_score(is_class, probs[:, i]) if defined else np.nan)
        pr.append(average_precision_score(is_class, probs[:, i]) if defined else np.nan)
    share = support / support.sum()
    overall = {
        "accuracy": float((predicted == labels).mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float((precision * share).sum()),
        "weighted_recall": float((recall * share).sum()),
        "weighted_f1": float((f1 * share).sum()),
        "macro_roc_auc": float(np.nanmean(roc)),
        "macro_pr_auc": float(np.nanmean(pr)),
        "melanoma_recall": float(recall[classes.index("mel")]),
    }
    per_class = pd.DataFrame({
        "class": classes, "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc, "pr_auc": pr, "support": support,
    })
    return overall, per_class, matrix


def bootstrap_intervals(labels: np.ndarray, predicted: np.ndarray, lesions: np.ndarray,
                        num_classes: int, samples: int, level: float, seed: int) -> dict:
    """Confidence intervals for accuracy and macro-F1.

    Whole lesions are resampled, not single images: photos of the same lesion are
    not independent, and treating them as independent would make the intervals
    look narrower than they are.
    """
    _, lesion_ids = np.unique(lesions, return_inverse=True)
    n = lesion_ids.max() + 1
    # One small confusion matrix per lesion. A resample is then a weighted sum of them.
    per_lesion = np.zeros((n, num_classes * num_classes))
    np.add.at(per_lesion, (lesion_ids, labels * num_classes + predicted), 1)
    draws = np.random.RandomState(seed).multinomial(n, np.full(n, 1 / n), size=samples)
    matrices = (draws @ per_lesion).reshape(samples, num_classes, num_classes)
    hits = np.diagonal(matrices, axis1=1, axis2=2)
    accuracy = hits.sum(1) / matrices.sum((1, 2))
    denominator = matrices.sum(1) + matrices.sum(2)  # 2TP + FP + FN
    f1 = np.divide(2 * hits, denominator, out=np.zeros_like(hits), where=denominator > 0).mean(1)
    tail = 100 * (1 - level) / 2
    result = {}
    for name, values in (("accuracy", accuracy), ("macro_f1", f1)):
        low, high = np.percentile(values, [tail, 100 - tail])
        result[f"{name}_low"], result[f"{name}_high"] = float(low), float(high)
    return result


def efficiency(model: nn.Module, image_size: int, warmup: int, runs: int) -> dict:
    """Parameters, size on disk and CPU time per image (batch size 1)."""
    model = model.cpu().float().eval()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    x = torch.randn(1, 3, image_size, image_size)
    times = []
    with torch.inference_mode():
        for i in range(warmup + runs):
            started = time.perf_counter()
            model(x)
            if i >= warmup:
                times.append((time.perf_counter() - started) * 1000)
    return {
        "parameters_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "size_mb": buffer.getbuffer().nbytes / 1024 ** 2,
        "latency_ms": float(np.mean(times)),
        "latency_ms_std": float(np.std(times)),
    }


def selection_score(macro_f1: float, melanoma_recall: float, cfg: dict) -> float:
    weight = cfg["selection"]["melanoma_weight"]
    return (1 - weight) * macro_f1 + weight * melanoma_recall


def rank_models(table: pd.DataFrame, cfg: dict) -> tuple[list[str], str]:
    """Rank the models using VALIDATION columns only, plus size and latency for ties."""
    table = table.assign(score=[
        selection_score(f1, recall, cfg)
        for f1, recall in zip(table["val_macro_f1"], table["val_melanoma_recall"])])
    top = table["score"].max()
    tied = table[table["score"] >= top - cfg["selection"]["tie_margin"]]
    winner = tied.sort_values(["size_mb", "latency_ms"]).iloc[0]
    rest = table[table["model"] != winner["model"]].sort_values("score", ascending=False)
    reason = f"validation score {winner['score']:.3f}"
    if len(tied) == 1:
        reason += ", the highest of all models"
    else:
        reason += (f", within {cfg['selection']['tie_margin']} of the top score {top:.3f}, "
                   "and the smallest of the tied models")
    return [winner["model"], *rest["model"]], reason


def check_targets(metrics: dict, cfg: dict) -> dict[str, dict]:
    return {name: {"value": float(metrics[name]), "target": target,
                   "met": bool(metrics[name] >= target)}
            for name, target in cfg["evaluation"]["targets"].items()}
