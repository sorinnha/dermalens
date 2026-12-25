"""Export of the deployable model, and prediction code used by the Streamlit app."""
from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.calibration import normalised_entropy
from src.data import eval_transform, to_cache_image
from src.gradcam import gradcam
from src.models import build_model, gradcam_layer
from src.utils import load_json, save_json, save_torch

MIN_SIDE = 100
MAX_ASPECT_RATIO = 3.0

RISK = {
    "mel": "malignant", "bcc": "malignant", "akiec": "pre-malignant",
    "bkl": "benign", "df": "benign", "nv": "benign", "vasc": "benign",
}
RISK_LABELS = {
    "malignant": "Malignant",
    "pre-malignant": "Pre-malignant / in situ",
    "benign": "Benign",
}


class ImageError(ValueError):
    """The uploaded file cannot be used. The message is written for the user."""


def read_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ("JPEG", "MPO", "PNG"):
            raise ImageError("Please upload a JPG or PNG image.")
        image = ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except Exception as error:
        raise ImageError("This file could not be read as an image. It may be damaged.") from error
    width, height = image.size
    if min(width, height) < MIN_SIDE:
        raise ImageError(f"This image is only {width} x {height} pixels. "
                         f"Both sides must be at least {MIN_SIDE} pixels.")
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        raise ImageError("This image is very long and narrow. Please crop it around the lesion.")
    return image


@dataclass
class Prediction:
    probabilities: dict[str, float]
    label: str
    confidence: float
    entropy: float
    uncertain: bool
    inference_ms: float
    heatmap: np.ndarray


class Predictor:
    """Loads one exported model on the CPU."""

    def __init__(self, weights: Path, config: Path) -> None:
        self.config = load_json(config)
        self.classes = self.config["classes"]
        self.model = build_model(self.config["architecture"], len(self.classes))
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict({key: value.float() if value.is_floating_point() else value
                                    for key, value in state.items()})
        self.model.eval().requires_grad_(False)
        self.layer = gradcam_layer(self.model, self.config["architecture"])
        self.transform = eval_transform(self.config["image_size"])
        self.lock = threading.Lock()  # Streamlit shares this object between users

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Exactly the two steps used for the validation and test images."""
        return self.transform(to_cache_image(image, self.config["cache_size"])).unsqueeze(0)

    def predict(self, image: Image.Image) -> Prediction:
        with self.lock:
            started = time.perf_counter()
            x = self.preprocess(image)
            with torch.inference_mode():
                logits = self.model(x)
            elapsed = (time.perf_counter() - started) * 1000
            heatmap = gradcam(self.model, self.layer, x)[0]
        probs = torch.softmax(logits[0].double() / self.config["temperature"], 0).numpy()
        confidence, entropy = float(probs.max()), float(normalised_entropy(probs))
        return Prediction(
            probabilities=dict(zip(self.classes, map(float, probs))),
            label=self.classes[int(probs.argmax())],
            confidence=confidence,
            entropy=entropy,
            uncertain=(confidence < self.config["confidence_threshold"]
                       or entropy > self.config["entropy_threshold"]),
            inference_ms=elapsed,
            heatmap=heatmap,
        )


def export_model(state: dict[str, torch.Tensor], weights: Path, config: Path, details: dict,
                 cfg: dict) -> str:
    """Save a state_dict and its JSON config. Large models are stored as 16-bit floats."""
    size_mb = sum(t.numel() * t.element_size() for t in state.values()) / 1024 ** 2
    half = size_mb > cfg["app"]["fp16_above_mb"]
    # clone() drops any extra storage, .contiguous() keeps the file as small as possible
    save_torch(weights, {
        key: (value.half() if half and value.is_floating_point() else value).cpu().contiguous().clone()
        for key, value in state.items()})
    save_json(config, {
        **details,
        "classes": cfg["classes"],
        "cache_size": cfg["data"]["cache_size"],
        "image_size": cfg["data"]["image_size"],
        "confidence_threshold": cfg["app"]["confidence_threshold"],
        "entropy_threshold": cfg["app"]["entropy_threshold"],
        "precision": "fp16" if half else "fp32",
    })
    return f"{weights.name}: {weights.stat().st_size / 1024 ** 2:.1f} MB ({'fp16' if half else 'fp32'})"
