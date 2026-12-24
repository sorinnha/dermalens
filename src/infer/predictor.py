from pathlib import Path
from time import perf_counter
from typing import Dict, Tuple


RISK_TIERS = {
    "mel": "Higher concern",
    "bcc": "Higher concern",
    "akiec": "Intermediate concern",
    "bkl": "Lower concern",
    "df": "Lower concern",
    "nv": "Lower concern",
    "vasc": "Lower concern",
}


class DermaLensPredictor:
    def __init__(self, model_path: str | Path, config_path: str | Path) -> None:
        import json
        import torch

        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                "Model not trained yet. Expected models/best_model.pt."
            )
        with self.config_path.open("r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.class_names = list(self.config["class_names"])
        self.image_size = int(self.config["image_size"])
        self.temperature = float(self.config.get("temperature", 1.0))
        from src.models.build_model import build_model

        self.model = build_model(
            self.config["architecture"],
            len(self.class_names),
            pretrained=False,
        )
        checkpoint = torch.load(self.model_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state)
        self.model.cpu().eval()

    def preprocess(self, image):
        from PIL import Image
        import torchvision.transforms as T

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        transform = T.Compose(
            [
                T.Resize(self.image_size),
                T.CenterCrop(self.image_size),
                T.ToTensor(),
                T.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        return transform(image.convert("RGB")).unsqueeze(0)

    def predict(self, image) -> tuple:
        import torch

        tensor = self.preprocess(image)
        started = perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(
                logits / self.temperature, dim=1
            ).squeeze(0)
        elapsed_ms = (perf_counter() - started) * 1000.0
        values = {
            name: float(probability)
            for name, probability in zip(
                self.class_names, probabilities.cpu().numpy()
            )
        }
        predicted = max(values, key=values.get)
        confidence = values[predicted]
        entropy = float(
            -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum().item()
        )
        return values, predicted, confidence, elapsed_ms, entropy
