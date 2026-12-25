"""Is a confidence of 80% right 80% of the time? ECE and temperature scaling."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float64) / temperature, dim=1).numpy()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find the T that minimises the loss of softmax(logits / T).

    Call this with VALIDATION logits only. Dividing by T never changes the
    predicted class, only how confident the model claims to be.
    """
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.detach().exp())
    return float(np.clip(temperature, 0.05, 20.0)) if np.isfinite(temperature) else 1.0


def reliability_bins(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> list[dict]:
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == labels
    which = np.clip(np.ceil(confidence * bins).astype(int) - 1, 0, bins - 1)
    table = []
    for i in range(bins):
        inside = which == i
        table.append({
            "low": i / bins, "high": (i + 1) / bins, "count": int(inside.sum()),
            "confidence": float(confidence[inside].mean()) if inside.any() else None,
            "accuracy": float(correct[inside].mean()) if inside.any() else None,
        })
    return table


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    return sum(row["count"] / len(labels) * abs(row["accuracy"] - row["confidence"])
               for row in reliability_bins(labels, probs, bins) if row["count"])


def normalised_entropy(probs: np.ndarray) -> np.ndarray:
    """0 = completely sure, 1 = all classes equally likely."""
    clipped = np.clip(probs, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=-1) / np.log(probs.shape[-1])
