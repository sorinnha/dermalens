from pathlib import Path
from typing import Dict


def resolve_project_paths(project_root: str | Path, config: Dict) -> Dict:
    root = Path(project_root).resolve()
    data_root = root / "data"

    data_config = config.setdefault("data", {})
    metadata = data_config.get("metadata_csv", "data/HAM10000_metadata.csv")
    metadata_path = Path(metadata)
    if not metadata_path.is_absolute():
        metadata_path = data_root / metadata_path.name
    data_config["metadata_csv"] = str(metadata_path)

    image_dirs = data_config.get("image_dirs", [])
    data_config["image_dirs"] = [
        str(root / path if not Path(path).is_absolute() else path)
        if "HAM10000" in Path(path).name
        else str(root / path if not Path(path).is_absolute() else path)
        for path in image_dirs
    ]

    cache_dir = data_config.get("cache_dir", "data/images_256")
    cache_path = Path(cache_dir)
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    data_config["cache_dir"] = str(cache_path)

    split_dir = data_config.get("split_dir", "data/splits")
    split_path = Path(split_dir)
    if not split_path.is_absolute():
        split_path = root / split_path
    data_config["split_dir"] = str(split_path)
    return config
