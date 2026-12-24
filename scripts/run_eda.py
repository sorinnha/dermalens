import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_yaml
from src.utils.paths import resolve_project_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--root", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    import pandas as pd
    import matplotlib.pyplot as plt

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
    metadata_path = Path(config["data"]["metadata_csv"])
    if not metadata_path.exists():
        print(f"Dataset metadata not found: {metadata_path}")
        print("No EDA figures or results have been fabricated.")
        return

    train_split = Path(config["data"]["split_dir"]) / "train.csv"
    if not train_split.exists():
        raise FileNotFoundError(
            f"Training preparation has not completed: missing {train_split}. "
            "Run scripts/prepare_data.py first."
        )
    frame = pd.read_csv(train_split)
    reports = Path(args.output_dir).resolve() if args.output_dir else project_root / "reports"
    if not reports.is_absolute():
        reports = project_root / reports
    reports.mkdir(parents=True, exist_ok=True)

    counts = frame["dx"].value_counts().reindex(config["class_names"], fill_value=0)
    counts.plot(kind="bar", title="Training-Set HAM10000 Class Distribution")
    plt.xlabel("Lesion class")
    plt.ylabel("Training image count")
    plt.tight_layout()
    plt.savefig(reports / "class_distribution.png")
    plt.close()

    cache_dir = Path(config["data"]["cache_dir"])
    source_dirs = [Path(path) for path in config["data"]["image_dirs"]]
    if cache_dir.is_dir():
        image_dirs = [cache_dir] + source_dirs
    else:
        image_dirs = source_dirs
    existing_dirs = [path for path in image_dirs if path.is_dir()]
    if existing_dirs:
        from PIL import Image
        import numpy as np

        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        for index, class_name in enumerate(config["class_names"]):
            row = frame[frame["dx"] == class_name].head(1)
            if len(row):
                image_id = str(row.iloc[0]["image_id"])
                image_path = next(
                    (
                        path
                        for directory in existing_dirs
                        for path in [directory / f"{image_id}.jpg"]
                        if path.exists()
                    ),
                    None,
                )
                if image_path is not None:
                    with Image.open(image_path) as source:
                        axes[index].imshow(np.asarray(source.convert("RGB")))
            axes[index].set_title(class_name)
            axes[index].axis("off")
        axes[-1].axis("off")
        fig.suptitle("Training-Set HAM10000 Sample Grid")
        plt.tight_layout()
        plt.savefig(reports / "sample_grid.png")
        plt.close()

    summaries = {
        "age": frame["age"].describe().to_dict() if "age" in frame else {},
        "sex": frame["sex"].value_counts(dropna=False).to_dict() if "sex" in frame else {},
        "localization": (
            frame["localization"].value_counts(dropna=False).to_dict()
            if "localization" in frame
            else {}
        ),
    }
    import json

    (reports / "eda_summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )
    print("EDA artifacts written when source data was available.")


if __name__ == "__main__":
    main()
