"""Grad-CAM, shared by the evaluation and the app.

Written directly in PyTorch instead of using the pytorch-grad-cam package,
because that package installs opencv-python, which breaks on Streamlit Cloud
(missing libGL). tests/test_core.py compares the result with that package.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def gradcam(model: nn.Module, layer: nn.Module, x: torch.Tensor,
            classes: list[int] | None = None) -> np.ndarray:
    """Return one heatmap in [0, 1] per image, at the input resolution.

    classes: the class to explain for each image, default is the predicted one.
    """
    captured: list[torch.Tensor] = []
    hook = layer.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.enable_grad():
            logits = model(x.detach().clone().requires_grad_(True))
    finally:
        hook.remove()
    activation = captured[0]
    chosen = logits.argmax(1) if classes is None else torch.as_tensor(classes, device=x.device)
    score = logits.gather(1, chosen.view(-1, 1)).sum()
    gradient = torch.autograd.grad(score, activation)[0]

    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    low, high = cam.amin(dim=(1, 2), keepdim=True), cam.amax(dim=(1, 2), keepdim=True)
    return ((cam - low) / (high - low).clamp_min(1e-8)).cpu().numpy()


def overlay(image: Image.Image, cam: np.ndarray, strength: float = 0.5) -> Image.Image:
    """Paint the heatmap over the image. Red = most important for the prediction."""
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    value = np.asarray(heat, dtype=np.float32)[..., None] / 255
    centres = np.array([3.0, 2.0, 1.0], dtype=np.float32)  # red, green, blue peaks
    colour = np.clip(1.5 - np.abs(4 * value - centres), 0, 1) * 255
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray(((1 - strength) * base + strength * colour).astype(np.uint8))


def centre_share(cam: np.ndarray) -> float:
    """Share of the heatmap inside the central half (by width and height).

    HAM10000 lesions are mostly centred, so this is a rough check of whether the
    model looks at the lesion. A heatmap spread evenly would score 0.25.
    """
    height, width = cam.shape
    centre = cam[height // 4: height - height // 4, width // 4: width - width // 4]
    return float(centre.sum() / max(cam.sum(), 1e-8))
