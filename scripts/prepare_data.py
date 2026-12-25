"""Step 1: find or download HAM10000, create the splits, cache the images, draw EDA plots.

    python scripts/prepare_data.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import plots
from src.data import (LesionDataset, build_cache, check_splits, find_raw_files, load_frames,
                      load_metadata, load_splits, make_splits, save_splits)
from src.utils import (Outputs, load_config, log, resolve, run_script, save_json, setup_logging)

DATASET = "kmader/skin-cancer-mnist-ham10000"
MANUAL = """
The dataset could not be downloaded automatically. Please download it by hand:

  1. Open https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
  2. Sign in (a free account is enough) and click Download. The file is about 3 GB.
  3. Unzip it into this folder:
       {folder}
     It must then contain HAM10000_metadata.csv, HAM10000_images_part_1 and
     HAM10000_images_part_2.
  4. Run this command again.
"""


def download(raw_dir: Path):
    """Try kagglehub first (no account needed for public datasets), then the Kaggle CLI."""
    try:
        import kagglehub

        log.info("Downloading HAM10000 with kagglehub (about 3 GB) ...")
        found = find_raw_files(Path(kagglehub.dataset_download(DATASET)))
        if found:
            return found
    except Exception as error:
        log.info("kagglehub did not work: %s", error)
    if shutil.which("kaggle"):
        log.info("Downloading HAM10000 with the Kaggle CLI ...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(raw_dir),
                        "--unzip"], check=False)
        return find_raw_files(raw_dir)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-dir", help="folder with the dataset, default: data/raw")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--regenerate-splits", action="store_true",
                        help="replace the saved splits (all models must then be trained again)")
    args = parser.parse_args()
    setup_logging("prepare_data")
    cfg = load_config(args.config)
    data, classes = cfg["data"], cfg["classes"]
    raw_dir = resolve(args.raw_dir or data["raw_dir"])
    split_dir, cache_dir = resolve(data["split_dir"]), resolve(data["cache_dir"])

    found = find_raw_files(raw_dir) or (None if args.no_download else download(raw_dir))
    if not found:
        print(MANUAL.format(folder=raw_dir))
        raise SystemExit(1)
    metadata_path, images = found
    log.info("Dataset found: %s", metadata_path.parent)
    meta = load_metadata(metadata_path, images, classes)
    log.info("%d images of %d lesions", len(meta), meta["lesion_id"].nunique())

    splits = None if args.regenerate_splits else load_splits(split_dir)
    if splits:
        log.info("Using the saved splits in %s", split_dir)
    else:
        splits = make_splits(meta, classes, data["train_fraction"], data["val_fraction"],
                             cfg["seed"])
        save_splits(splits, split_dir)
        log.info("Saved new splits to %s", split_dir)
    check = check_splits(splits, classes, meta)
    save_json(split_dir / "leakage_check.json", check)
    log.info("LEAKAGE CHECK")
    for pair in ("train_val", "train_test", "val_test"):
        log.info("  lesions shared by %-10s %d", pair.replace("_", " / "),
                 check[f"shared_lesions_{pair}"])
    log.info("  images per split    %s", check["images"])
    log.info("  passed")

    build_cache(meta, images, cache_dir, data["cache_size"])

    figures = Outputs().create().figures
    frames = load_frames(cfg, split_dir, cache_dir)
    plots.class_distribution(meta, classes, figures / "eda_class_distribution.png")
    plots.split_distribution(splits, classes, figures / "eda_splits.png")
    plots.metadata_summary(meta, classes, figures / "eda_metadata.png")
    plots.sample_grid(LesionDataset(frames["train"], cache_dir, None), frames["train"], classes,
                      figures / "eda_samples.png", cfg["seed"])
    log.info("Plots saved to %s", figures)
    log.info("Next: python scripts/run_all_models.py --smoke-test")


if __name__ == "__main__":
    run_script(main)
