import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_yaml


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
    data_root = Path(args.data_root).resolve() if args.data_root else project_root / "data"
    config["data"]["metadata_csv"] = str(data_root / Path(config["data"]["metadata_csv"]).name)
    config["data"]["image_dirs"] = [
        str(data_root / Path(path).name)
        for path in config["data"]["image_dirs"]
    ]
    metadata_path = Path(config["data"]["metadata_csv"])
    if not metadata_path.exists():
        print(f"Dataset metadata not found: {metadata_path}")
        print("No EDA figures or results have been fabricated.")
        return

    frame = pd.read_csv(metadata_path)
    reports = Path(args.output_dir).resolve() if args.output_dir else project_root / "reports"
    if not reports.is_absolute():
        reports = project_root / reports
    reports.mkdir(parents=True, exist_ok=True)

    counts = frame["dx"].value_counts().reindex(config["class_names"], fill_value=0)
    counts.plot(kind="bar", title="HAM10000 Class Distribution")
    plt.tight_layout()
    plt.savefig(reports / "class_distribution.png")
    plt.close()

    image_dir = next(
        (Path(path) for path in config["data"]["image_dirs"] if Path(path).exists()),
        None,
    )
    if image_dir is not None:
        from PIL import Image
        import numpy as np

        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        for index, class_name in enumerate(config["class_names"]):
            row = frame[frame["dx"] == class_name].head(1)
            if len(row):
                image_path = image_dir / f"{row.iloc[0]['image_id']}.jpg"
                if image_path.exists():
                    axes[index].imshow(np.asarray(Image.open(image_path).convert("RGB")))
            axes[index].set_title(class_name)
            axes[index].axis("off")
        axes[-1].axis("off")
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
