from pathlib import Path
from typing import Dict, Optional, Sequence


class HAM10000Dataset:
    def __init__(
        self,
        split_csv: str | Path,
        class_names: Sequence[str],
        image_dir: str | Path,
        transform=None,
        cache_size: Optional[int] = None,
    ) -> None:
        import pandas as pd

        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.image_dir = Path(image_dir)
        self.transform = transform
        frame = pd.read_csv(split_csv)
        required = {"image_id", "dx"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Split missing required columns: {sorted(missing)}")
        unknown = set(frame["dx"].astype(str)).difference(self.class_to_idx)
        if unknown:
            raise ValueError(f"Split contains unknown diagnoses: {sorted(unknown)}")
        self.image_paths = [
            self.image_dir / f"{image_id}.jpg"
            for image_id in frame["image_id"].astype(str)
        ]
        self.labels = [
            self.class_to_idx[str(diagnosis)]
            for diagnosis in frame["dx"]
        ]
        missing_paths = [path for path in self.image_paths if not path.exists()]
        if missing_paths:
            raise FileNotFoundError(
                f"Missing cached images: {len(missing_paths)} "
                f"(first example: {missing_paths[0]})"
            )
        if cache_size is not None:
            try:
                from PIL import Image
            except ImportError as exc:
                raise ImportError("Pillow is required to validate cached images") from exc
            for path in self.image_paths:
                try:
                    with Image.open(path) as image:
                        if image.format != "JPEG":
                            raise RuntimeError(
                                f"Incompatible cache format {image.format or 'unknown'} for {path}"
                            )
                        image.load()
                        if image.size != (cache_size, cache_size):
                            raise RuntimeError(
                                f"Incompatible cache dimension {image.size} for {path}; "
                                f"expected {(cache_size, cache_size)}"
                            )
                        if image.mode not in {"RGB", "L"}:
                            raise RuntimeError(
                                f"Incompatible cache mode {image.mode} for {path}"
                            )
                except RuntimeError:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"Corrupted cached image {path}: {exc}") from exc

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        from PIL import Image

        image_path = self.image_paths[index]
        try:
            with Image.open(image_path) as source:
                source.load()
                if source.mode not in {"RGB", "L"}:
                    raise RuntimeError(
                        f"Cached image mode is incompatible with RGB: {source.mode}"
                    )
                image = source.convert("RGB")
                if self.transform is not None:
                    image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not read cached image {image_path}: {exc}") from exc
        label = self.labels[index]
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
