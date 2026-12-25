"""HAM10000: metadata checks, lesion-level splits, image cache, transforms, loaders."""
from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src.utils import UserError, load_json, log, save_json

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test")
EXPECTED_IMAGES = 10015

FULL_NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus (mole)",
    "vasc": "Vascular lesion",
}


# ---------------------------------------------------------------- raw files
def find_raw_files(folder: Path) -> tuple[Path, dict[str, Path]] | None:
    """Look for the metadata CSV and the JPG files anywhere below folder."""
    if not folder.is_dir():
        return None
    metadata = sorted(folder.rglob("HAM10000_metadata.csv"))
    images = {path.stem: path for path in sorted(folder.rglob("ISIC_*.jpg"))}
    return (metadata[0], images) if metadata and images else None


def load_metadata(csv_path: Path, images: dict[str, Path], classes: list[str]) -> pd.DataFrame:
    """Read the metadata and stop early if anything would make the results wrong."""
    meta = pd.read_csv(csv_path)
    missing = {"lesion_id", "image_id", "dx"} - set(meta.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing the columns {sorted(missing)}")
    if meta[["lesion_id", "image_id", "dx"]].isna().any().any():
        raise ValueError("The metadata has empty lesion_id, image_id or dx values")
    if meta["image_id"].duplicated().any():
        raise ValueError("The metadata lists the same image_id twice")
    if set(meta["dx"]) != set(classes):
        raise ValueError(f"Expected the classes {classes}, found {sorted(set(meta['dx']))}")
    if (meta.groupby("lesion_id")["dx"].nunique() > 1).any():
        raise ValueError("Some lesions have more than one diagnosis")
    absent = sorted(set(meta["image_id"]) - set(images))
    if absent:
        raise UserError(f"{len(absent)} images from the metadata were not found, for example "
                        f"{absent[:3]}. Check that both image folders were unzipped.")
    if len(meta) != EXPECTED_IMAGES:
        log.warning("Note: %d images found, the full dataset has %d.", len(meta), EXPECTED_IMAGES)
    return meta.sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------- splits
def make_splits(meta: pd.DataFrame, classes: list[str], train: float, val: float,
                seed: int) -> dict[str, pd.DataFrame]:
    """Stratified split of LESIONS, so all images of a lesion stay together.

    For each class the lesions are shuffled and cut where 70% and 85% of that
    class's images are reached.
    """
    rng = np.random.RandomState(seed)
    lesions = meta.groupby("lesion_id").agg(dx=("dx", "first"), images=("image_id", "size"))
    lesions = lesions.sort_index()
    part_of: dict[str, str] = {}
    for dx in classes:
        ids = lesions.index[lesions["dx"] == dx].to_numpy(copy=True)
        rng.shuffle(ids)
        images = lesions.loc[ids, "images"].to_numpy()
        middle = (np.cumsum(images) - images / 2) / images.sum()
        parts = np.where(middle < train, "train", np.where(middle < train + val, "val", "test"))
        part_of.update(zip(ids, parts))
    assigned = meta["lesion_id"].map(part_of)
    return {name: meta[assigned == name].reset_index(drop=True) for name in SPLITS}


def check_splits(splits: dict[str, pd.DataFrame], classes: list[str],
                 meta: pd.DataFrame | None = None) -> dict:
    """Prove that no lesion is in two splits. Raises if the check fails."""
    lesions = {name: set(frame["lesion_id"]) for name, frame in splits.items()}
    images = {name: set(frame["image_id"]) for name, frame in splits.items()}
    result = {
        "shared_lesions_train_val": len(lesions["train"] & lesions["val"]),
        "shared_lesions_train_test": len(lesions["train"] & lesions["test"]),
        "shared_lesions_val_test": len(lesions["val"] & lesions["test"]),
        "lesions": {name: len(ids) for name, ids in lesions.items()},
        "images": {name: len(frame) for name, frame in splits.items()},
    }
    shared = sum(value for key, value in result.items() if key.startswith("shared"))
    result["passed"] = shared == 0
    if shared:
        raise RuntimeError(f"DATA LEAKAGE: {shared} lesions are in more than one split")
    if sum(map(len, images.values())) != len(set().union(*images.values())):
        raise RuntimeError("An image is in more than one split")
    for name, frame in splits.items():
        if set(frame["dx"]) != set(classes):
            raise RuntimeError(f"The {name} split does not contain all classes")
    if meta is not None:
        saved = pd.concat(splits.values())[["image_id", "lesion_id", "dx"]]
        saved = saved.sort_values("image_id").reset_index(drop=True)
        if not saved.equals(meta[["image_id", "lesion_id", "dx"]]):
            raise UserError("The saved splits do not match the dataset. "
                            "Run: python scripts/prepare_data.py --regenerate-splits")
    return result


def save_splits(splits: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")


def load_splits(folder: Path) -> dict[str, pd.DataFrame] | None:
    paths = [folder / f"{name}.csv" for name in SPLITS]
    if not all(path.exists() for path in paths):
        return None
    return {name: pd.read_csv(path) for name, path in zip(SPLITS, paths)}


def splits_hash(splits: dict[str, pd.DataFrame]) -> str:
    """Identifies the exact split, so every model can prove it used the same one."""
    digest = hashlib.sha256()
    for name in SPLITS:
        digest.update((name + ",".join(sorted(splits[name]["image_id"]))).encode())
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------- preprocessing
def to_cache_image(image: Image.Image, size: int) -> Image.Image:
    """Step 1 of preprocessing. Used for the cache AND by the app."""
    image = image.convert("RGB")
    return image if image.size == (size, size) else image.resize((size, size), Image.BICUBIC)


def eval_transform(image_size: int) -> T.Compose:
    """Step 2 of preprocessing for validation, test and the app."""
    return T.Compose([
        T.Resize((image_size, image_size), InterpolationMode.BILINEAR, antialias=True),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(cfg: dict) -> T.Compose:
    aug = cfg["augmentation"]
    fill = tuple(int(255 * value) for value in IMAGENET_MEAN)  # neutral corners
    return T.Compose([
        T.RandomRotation(aug["rotation_degrees"], InterpolationMode.BILINEAR, fill=fill),
        T.RandomResizedCrop(cfg["data"]["image_size"], scale=tuple(aug["crop_scale"]),
                            ratio=tuple(aug["crop_ratio"]), antialias=True),
        T.RandomHorizontalFlip(aug["hflip"]),
        T.RandomVerticalFlip(aug["vflip"]),
        T.ColorJitter(aug["brightness"], aug["contrast"], aug["saturation"], aug["hue"]),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------- cache
def build_cache(meta: pd.DataFrame, images: dict[str, Path], folder: Path, size: int) -> None:
    """Resize every image once and store them in one uint8 array on disk (about 2 GB)."""
    from tqdm import tqdm

    folder.mkdir(parents=True, exist_ok=True)
    array_path, info_path = folder / "images.npy", folder / "info.json"
    info = {"size": size, "ids": hashlib.sha256(",".join(meta["image_id"]).encode()).hexdigest()}
    if array_path.exists() and info_path.exists() and load_json(info_path) == info:
        log.info("Image cache already complete: %s", array_path)
    else:
        info_path.unlink(missing_ok=True)
        array = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.uint8,
                                          shape=(len(meta), size, size, 3))

        def work(job: tuple[int, str]) -> str | None:
            row, image_id = job
            try:
                with Image.open(images[image_id]) as image:
                    array[row] = np.asarray(to_cache_image(image, size))
                return None
            except Exception as error:  # collect all bad files, then report them together
                return f"{images[image_id]}: {error}"

        with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
            jobs = pool.map(work, enumerate(meta["image_id"]))
            problems = [p for p in tqdm(jobs, total=len(meta), desc="Resizing", disable=None) if p]
        array.flush()
        del array
        if problems:
            raise RuntimeError(f"{len(problems)} images could not be read:\n"
                               + "\n".join(problems[:10]))
        save_json(info_path, info)
        log.info("Cached %d images at %dx%d: %s", len(meta), size, size, array_path)
    index = pd.DataFrame({"image_id": meta["image_id"], "cache_row": range(len(meta)),
                          "raw_path": [str(images[i].resolve()) for i in meta["image_id"]]})
    index.to_csv(folder / "index.csv", index=False)


def load_frames(cfg: dict, split_dir: Path, cache_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the saved splits, repeat the leakage check, add labels and cache rows."""
    splits = load_splits(split_dir)
    if splits is None or not (cache_dir / "info.json").exists():
        raise UserError("The data is not prepared yet. Run: python scripts/prepare_data.py")
    check_splits(splits, cfg["classes"])
    index = pd.read_csv(cache_dir / "index.csv")
    label_of = {name: i for i, name in enumerate(cfg["classes"])}
    frames = {}
    for name, frame in splits.items():
        merged = frame.merge(index, on="image_id", how="left", validate="one_to_one")
        if merged["cache_row"].isna().any():
            raise UserError("The image cache does not match the splits. "
                            "Run: python scripts/prepare_data.py")
        merged["cache_row"] = merged["cache_row"].astype(int)
        merged["label"] = merged["dx"].map(label_of)
        frames[name] = merged
    return frames


def take_fraction(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Small stratified sample for the smoke test, with at least 3 images per class."""
    parts = [group.sample(min(len(group), max(3, round(len(group) * fraction))), random_state=seed)
             for _, group in frame.groupby("dx")]
    return pd.concat(parts).sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------- dataset
class LesionDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, cache_dir: Path, transform) -> None:
        self.rows = frame["cache_row"].to_numpy()
        self.labels = frame["label"].to_numpy()
        self.path = cache_dir / "images.npy"
        self.transform = transform
        self._images = None

    def __getstate__(self) -> dict:
        # Never copy the image array into worker processes, each one reopens it.
        return {**self.__dict__, "_images": None}

    def __len__(self) -> int:
        return len(self.rows)

    def image(self, index: int) -> Image.Image:
        if self._images is None:
            self._images = np.load(self.path, mmap_mode="r")
        return Image.fromarray(np.array(self._images[self.rows[index]]))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.image(index)), int(self.labels[index])


def make_loader(frame: pd.DataFrame, cfg: dict, cache_dir: Path, device: torch.device,
                train: bool) -> DataLoader:
    options = cfg["training"]
    transform = train_transform(cfg) if train else eval_transform(cfg["data"]["image_size"])
    dataset = LesionDataset(frame, cache_dir, transform)
    workers = options["num_workers"]
    if workers == "auto":
        workers = min(4, os.cpu_count() or 1)
    sampler = None
    if train and options["imbalance"] == "sampler":
        counts = frame["label"].value_counts()
        weights = 1.0 / frame["label"].map(counts).to_numpy(copy=True)
        sampler = WeightedRandomSampler(torch.from_numpy(weights), len(frame), replacement=True)
    batch_size = min(options["batch_size"], len(frame))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        # A last batch with a single image would break BatchNorm.
        drop_last=train and len(frame) % batch_size == 1,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        # Starting workers is slow on Windows and macOS, so keep them alive there.
        persistent_workers=workers > 0 and sys.platform != "linux",
    )
