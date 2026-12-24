from typing import Iterable


def compute_class_weights(metadata_frame, class_names: Iterable[str]):
    import numpy as np

    counts = metadata_frame["dx"].value_counts()
    weights = np.asarray([len(metadata_frame) / (len(class_names) * counts.get(name, 1)) for name in class_names],
                         dtype="float32")
    return weights


def get_loss(loss_name: str, class_weights=None, label_smoothing: float = 0.05):
    import torch
    from torch import nn

    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, dtype=torch.float32)
    if loss_name == "focal":
        class FocalLoss(nn.Module):
            def __init__(self, weight, gamma: float = 2.0):
                super().__init__()
                self.weight = weight
                self.gamma = gamma

            def forward(self, logits, targets):
                log_probs = torch.nn.functional.log_softmax(logits, dim=1)
                probs = log_probs.exp()
                targets_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                targets_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                losses = -((1 - targets_probs) ** self.gamma) * targets_log_probs
                if self.weight is not None:
                    losses = losses * self.weight.to(logits.device).gather(0, targets)
                return losses.mean()

        return FocalLoss(weight)

    class WeightedCrossEntropyLoss(nn.Module):
        def __init__(self, weight, smoothing: float):
            super().__init__()
            self.weight = weight
            self.smoothing = smoothing

        def forward(self, logits, targets):
            weight = self.weight.to(logits.device) if self.weight is not None else None
            loss = nn.functional.cross_entropy(
                logits,
                targets,
                weight=weight,
                label_smoothing=self.smoothing,
            )
            return loss

    return WeightedCrossEntropyLoss(weight, label_smoothing)
