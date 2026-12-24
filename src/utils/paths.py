from pathlib import Path
from typing import Dict


def resolve_project_paths(
    project_root: str | Path,
    config: Dict,
    data_root: str | Path | None = None,
) -> Dict:
    root = Path(project_root).resolve()
    override_root = Path(data_root).resolve() if data_root is not None else None
    resolved = dict(config)
    resolved["data"] = dict(config.get("data", {}))
    data_config = resolved["data"]

    def resolve_relative(configured: str | Path) -> Path:
        path = Path(configured)
        if path.is_absolute():
            return path.resolve()
        if override_root is None:
            return (root / path).resolve()
        parts = path.parts
        if parts and parts[0] == "data":
            return (override_root.joinpath(*parts[1:])).resolve()
        return (override_root / path).resolve()

    data_config["metadata_csv"] = str(
        resolve_relative(data_config.get("metadata_csv", "data/HAM10000_metadata.csv"))
    )
    data_config["image_dirs"] = [
        str(resolve_relative(path))
        for path in data_config.get("image_dirs", [])
    ]
    data_config["cache_dir"] = str(
        resolve_relative(data_config.get("cache_dir", "data/images_256"))
    )
    data_config["split_dir"] = str(
        resolve_relative(data_config.get("split_dir", "data/splits"))
    )
    return resolved
