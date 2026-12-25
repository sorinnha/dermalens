"""The five architectures, plus the details that differ between them."""
from __future__ import annotations

import torch
from torch import nn

from src.utils import UserError

TIMM_MODELS = ("resnet50", "efficientnet_b0", "densenet121", "mobilenetv2_100")

DISPLAY_NAMES = {
    "custom_cnn": "Custom CNN",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "densenet121": "DenseNet121",
    "mobilenetv2_100": "MobileNetV2",
}


def display_name(key: str) -> str:
    """Readable name for a model or a result key such as resnet50_tuned_tta."""
    if key == "ensemble":
        return "Ensemble of top 2"
    if key.endswith("_tta"):
        return display_name(key.removesuffix("_tta")) + " + TTA"
    if key.endswith("_tuned"):
        return display_name(key.removesuffix("_tuned")) + " (tuned)"
    return DISPLAY_NAMES.get(key, key)


class ConvBlock(nn.Module):
    """(Conv-BN-ReLU) x2, then MaxPool and Dropout."""

    def __init__(self, inputs: int, outputs: int, dropout: float) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.pool(self.convs(x)))


class CustomCNN(nn.Module):
    """Baseline trained from scratch: five blocks, about 3.1M parameters."""

    def __init__(self, num_classes: int = 7, head_dropout: float = 0.2) -> None:
        super().__init__()
        widths = (3, 32, 64, 128, 256, 384)
        drops = (0.0, 0.05, 0.05, 0.10, 0.10)
        self.blocks = nn.Sequential(*[
            ConvBlock(widths[i], widths[i + 1], drops[i]) for i in range(5)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(head_dropout)
        self.classifier = nn.Linear(widths[-1], num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.pool(self.blocks(x)).flatten(1)))


def build_model(name: str, num_classes: int = 7, pretrained: bool = False,
                head_dropout: float = 0.2) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN(num_classes, head_dropout)
    if name not in TIMM_MODELS:
        raise ValueError(f"Unknown model: {name}")
    import timm

    try:
        return timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                                 drop_rate=head_dropout)
    except Exception as error:
        if not pretrained:
            raise
        raise UserError(f"Could not download the ImageNet weights for {name}. Check your internet "
                        "connection and run the same command again.") from error


def is_pretrained_architecture(name: str) -> bool:
    return name in TIMM_MODELS


def head_of(model: nn.Module, name: str) -> nn.Module:
    """The final linear layer, the only part that starts from random weights."""
    return model.classifier if name == "custom_cnn" else model.get_classifier()


def set_backbone_trainable(model: nn.Module, name: str, trainable: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable
    for parameter in head_of(model, name).parameters():
        parameter.requires_grad = True


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Last layer that still has a spatial map, chosen per architecture."""
    if name == "custom_cnn":
        return model.blocks[-1].convs      # 14x14, before the last pooling
    if name == "resnet50":
        return model.layer4[-1]            # 7x7, last residual block
    if name in ("efficientnet_b0", "mobilenetv2_100"):
        return model.bn2                   # 7x7, final conv + BN + activation
    if name == "densenet121":
        return model.features.norm5        # 7x7, final BN + ReLU
    raise ValueError(f"No Grad-CAM layer defined for {name}")
