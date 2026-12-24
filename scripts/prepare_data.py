import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import prepare_stratified_group_splits
from src.utils.config import load_yaml


def cache_images(config, limit=None):
    from PIL import Image

    source_dirs = [Path(path) for path in config["data"]["image_dirs"]]
    cache_dir = Path(config["data"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = int(config["data"]["cache_size"])
    count = 0
    for source_dir in source_dirs:
        if not source_dir.exists():
            print(f"WARNING: missing image directory {source_dir}")
            continue
        for source in source_dir.glob("*.jpg"):
            if limit is not None and count >= limit:
                return count
            destination = cache_dir / source.name
            if destination.exists():
                count += 1
                continue
            with Image.open(source) as image:
                image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(destination)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--root", default=None)
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    project_root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_yaml(config_path)
    data_root = Path(args.data_root).resolve() if args.data_root else project_root / "data"
    config["data"]["metadata_csv"] = str(data_root / Path(config["data"]["metadata_csv"]).name)
    config["data"]["image_dirs"] = [
        str(data_root / Path(path).name)
        for path in config["data"]["image_dirs"]
    ]
    config["data"]["cache_dir"] = str(data_root / "images_256")
    config["data"]["split_dir"] = str(data_root / "splits")
    if not args.cache_only:
        prepare_stratified_group_splits(
            config["data"]["metadata_csv"],
            config["data"]["split_dir"],
            config["seed"],
            train_fraction=float(config["split"]["train"]),
            val_fraction=float(config["split"]["val"]),
            test_fraction=float(config["split"]["test"]),
        )
    print(f"Cached or verified {cache_images(config, args.limit)} images")


if __name__ == "__main__":
    main()
