from pathlib import Path
from typing import Dict, Optional, Sequence


class HAM10000Dataset:
    def __init__(
        self,
        split_csv: str | Path,
        class_names: Sequence[str],
        image_dir: str | Path,
        transform=None,
    ) -> None:
        import pandas as pd

        self.frame = pd.read_csv(split_csv)
        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        from PIL import Image

        row = self.frame.iloc[index]
        image_path = self.image_dir / f"{row['image_id']}.jpg"
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.class_to_idx[str(row["dx"])]
        return image, label


def build_transforms(config: Dict, train: bool):
    import torchvision.transforms as T

    image_size = int(config["data"]["image_size"])
    normalize = T.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    if train:
        aug = config["augmentation"]
        jitter = aug["color_jitter"]
        crop_scale = tuple(aug["crop_scale"])
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=crop_scale),
                T.RandomHorizontalFlip(aug["horizontal_flip"]),
                T.RandomVerticalFlip(aug["vertical_flip"]),
                T.RandomRotation(aug["rotation_degrees"]),
                T.ColorJitter(
                    brightness=jitter["brightness"],
                    contrast=jitter["contrast"],
                    saturation=jitter["saturation"],
                    hue=jitter["hue"],
                ),
                T.ToTensor(),
                normalize,
            ]
        )
    return T.Compose(
        [
            T.Resize(image_size),
            T.CenterCrop(image_size),
            T.ToTensor(),
            normalize,
        ]
    )
