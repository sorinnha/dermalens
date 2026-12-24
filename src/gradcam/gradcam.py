from pathlib import Path
from typing import Optional


class GradCAM:
    def __init__(self, model) -> None:
        import torch
        from torch import nn

        self.model = model
        self.activations = None
        self.gradients = None
        candidates = []
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                candidates.append(module)
        if not candidates:
            raise RuntimeError("No convolutional layer found for Grad-CAM")
        self.target_layer = candidates[-1]
        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor, class_index: Optional[int] = None):
        import numpy as np
        import torch

        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        logits[0, class_index].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * self.activations).sum(dim=1, keepdim=True)
        heatmap = torch.relu(heatmap)
        heatmap -= heatmap.min()
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        heatmap = heatmap.squeeze().cpu().numpy()
        if heatmap.ndim == 2:
            heatmap = np.uint8(255 * heatmap)
        return heatmap

    def close(self) -> None:
        self.forward_hook.remove()
        self.backward_hook.remove()


def save_gradcam_grid(
    model,
    test_frame,
    class_names,
    image_dir,
    transform,
    output_path,
) -> None:
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image
    import numpy as np

    model.cpu().eval()
    cam = GradCAM(model)
    fig, axes = plt.subplots(2, len(class_names), figsize=(4 * len(class_names), 8))
    if len(class_names) == 1:
        axes = np.asarray([axes]).reshape(2, 1)

    for column, class_name in enumerate(class_names):
        rows = test_frame[test_frame["dx"] == class_name]
        examples = []
        for _, row in rows.iterrows():
            image_path = Path(image_dir) / f"{row['image_id']}.jpg"
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0)
            with torch.inference_mode():
                predicted = int(model(tensor).argmax(dim=1).item())
            examples.append((image, tensor, predicted, row["image_id"]))

        correct = next((item for item in examples if item[2] == class_names.index(class_name)), None)
        wrong = next((item for item in examples if item[2] != class_names.index(class_name)), None)
        for row_index, example in enumerate((correct, wrong)):
            axis = axes[row_index, column]
            if example is None:
                axis.axis("off")
                continue
            image, tensor, predicted, image_id = example
            heatmap = cam.generate(tensor, class_names.index(class_name))
            heatmap_image = Image.fromarray(heatmap).resize(image.size, Image.Resampling.BILINEAR)
            heatmap_array = np.asarray(heatmap_image) / 255.0
            original = np.asarray(image).astype(np.float32) / 255.0
            overlay = np.clip(original * 0.55 + np.stack(
                [heatmap_array, heatmap_array * 0.25, np.zeros_like(heatmap_array)],
                axis=-1,
            ), 0, 1)
            axis.imshow(overlay)
            axis.set_title(f"{class_name}\\n{'correct' if predicted == class_names.index(class_name) else 'wrong:' + class_names[predicted]}")
            axis.axis("off")
    fig.suptitle("Grad-CAM: correct and wrong examples per class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    cam.close()
