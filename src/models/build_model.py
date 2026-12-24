from typing import Tuple


def build_model(name: str, num_classes: int = 7, pretrained: bool = True):
    import torch
    from torch import nn

    if name == "custom_cnn":
        from src.models.custom_cnn import CustomCNN

        return CustomCNN(num_classes)

    try:
        import timm
    except ImportError as exc:
        raise ImportError("Training with timm or pretrained torchvision models requires ML dependencies") from exc

    alias = {
        "efficientnet_b0": "efficientnet_b0",
        "mobilenetv2_100": "mobilenetv2_100",
    }
    if name in alias:
        model = timm.create_model(alias[name], pretrained=pretrained, num_classes=num_classes)
        return model
    if name == "resnet50":
        model = timm.create_model("resnet50", pretrained=pretrained, num_classes=num_classes)
        return model
    if name == "densenet121":
        model = timm.create_model("densenet121", pretrained=pretrained, num_classes=num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")


def freeze_backbone(model, model_name: str) -> None:
    if model_name == "custom_cnn":
        return
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        lowered = name.lower()
        if "classifier" in lowered or "fc" in lowered or "head" in lowered:
            parameter.requires_grad = True


def unfreeze_backbone(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True
