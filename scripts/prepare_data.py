import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import reuse_or_create_splits, verify_splits
from src.utils.config import load_yaml
from src.utils.paths import resolve_project_paths


def verify_source_image_directories(config) -> list:
    source_dirs = [Path(path) for path in config["data"]["image_dirs"]]
    existing = [path for path in source_dirs if path.is_dir()]
    if not existing:
        raise FileNotFoundError(
            "No HAM10000 source image directories exist: "
            + ", ".join(str(path) for path in source_dirs)
        )
    missing = [path for path in source_dirs if not path.is_dir()]
    if missing:
        print("WARNING: missing source image directories: " + ", ".join(str(path) for path in missing))
    return existing


def verify_cache(config, require_complete: bool = True) -> dict:
    from PIL import Image
    import csv

    metadata_path = Path(config["data"]["metadata_csv"])
    cache_dir = Path(config["data"]["cache_dir"])
    cache_size = int(config["data"]["cache_size"])
    if not metadata_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")

    with metadata_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "lesion_id", "dx"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Metadata missing columns: {sorted(missing)}")
        metadata_ids = [row["image_id"].strip() for row in reader]

    missing_files = []
    wrong_dimensions = []
    corrupted = []
    for image_id in metadata_ids:
        cached = cache_dir / f"{image_id}.jpg"
        if not cached.exists():
            missing_files.append(image_id)
            continue
        try:
            with Image.open(cached) as image:
                image.verify()
            with Image.open(cached) as image:
                if image.size != (cache_size, cache_size):
                    wrong_dimensions.append((image_id, image.size))
        except Exception as exc:
            corrupted.append((image_id, str(exc)))

    result = {
        "metadata_images": len(metadata_ids),
        "missing": missing_files,
        "wrong_dimensions": wrong_dimensions,
        "corrupted": corrupted,
        "complete": not missing_files and not wrong_dimensions and not corrupted,
    }
    if require_complete and not result["complete"]:
        raise RuntimeError(
            "Cache verification failed: "
            f"{len(missing_files)} missing, "
            f"{len(wrong_dimensions)} wrong dimensions, "
            f"{len(corrupted)} corrupted"
        )
    return result


def cache_images(config, limit=None):
    from PIL import Image

    source_dirs = verify_source_image_directories(config)
    metadata_path = Path(config["data"]["metadata_csv"])
    if not metadata_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")
    import csv

    with metadata_path.open("r", newline="", encoding="utf-8") as handle:
        metadata_ids = {
            row["image_id"].strip()
            for row in csv.DictReader(handle)
            if row["image_id"].strip()
        }
    sources = {
        path.stem: path
        for directory in source_dirs
        for path in directory.glob("*.jpg")
        if path.stem in metadata_ids
    }
    missing_source_ids = sorted(metadata_ids.difference(sources))
    if missing_source_ids:
        raise FileNotFoundError(
            f"{len(missing_source_ids)} metadata images have no source file "
            f"(first examples: {missing_source_ids[:10]})"
        )

    cache_dir = Path(config["data"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = int(config["data"]["cache_size"])
    count = 0
    for image_id in sorted(metadata_ids):
        if limit is not None and count >= limit:
            break
        source = sources[image_id]
        destination = cache_dir / f"{image_id}.jpg"
        reusable = False
        if destination.exists():
            try:
                with Image.open(destination) as image:
                    reusable = image.size == (size, size)
                    if reusable:
                        image.verify()
            except Exception:
                reusable = False
        if reusable:
            count += 1
            continue
        try:
            with Image.open(source) as image:
                image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(destination)
        except Exception as exc:
            raise RuntimeError(f"Corrupted or unreadable source image {source}: {exc}") from exc
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--root", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--regenerate-splits",
        action="store_true",
        help="Deliberately regenerate splits and invalidate old experiment comparisons.",
    )
    args = parser.parse_args()
    project_root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_yaml(config_path)
    config = resolve_project_paths(project_root, config)
    data_root = Path(args.data_root).resolve() if args.data_root else project_root / "data"
    if args.data_root:
        config["data"]["metadata_csv"] = str(data_root / Path(config["data"]["metadata_csv"]).name)
        config["data"]["image_dirs"] = [
            str(data_root / Path(path).name)
            for path in config["data"]["image_dirs"]
        ]
        config["data"]["cache_dir"] = str(data_root / "images_256")
        config["data"]["split_dir"] = str(data_root / "splits")

    if args.limit is not None:
        print("WARNING: --limit is partial preparation and is not ready for full training.")
    if not args.cache_only:
        reuse_or_create_splits(
            config["data"]["metadata_csv"],
            config["data"]["split_dir"],
            seed=int(config["seed"]),
            train_fraction=float(config["split"]["train"]),
            val_fraction=float(config["split"]["val"]),
            test_fraction=float(config["split"]["test"]),
            class_names=config["class_names"],
            regenerate=args.regenerate_splits,
        )
    else:
        if args.regenerate_splits:
            raise ValueError("--regenerate-splits requires split generation; --cache-only cannot write splits")
    cached_count = cache_images(config, args.limit)
    print(f"Cached or verified {cached_count} images")
    if args.limit is None:
        verify_cache(config, require_complete=True)
        print("Cache verification passed.")


if __name__ == "__main__":
    main()
