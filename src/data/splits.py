from pathlib import Path
from typing import Dict, Tuple


def prepare_stratified_group_splits(
    metadata_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
) -> Dict[str, Path]:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    metadata = pd.read_csv(metadata_csv)
    required = {"image_id", "lesion_id", "dx"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")

    groups = metadata.groupby("lesion_id", sort=False).agg(dx=("dx", "first")).reset_index()
    train_val_groups, test_groups = train_test_split(
        groups, test_size=0.15, stratify=groups["dx"], random_state=seed
    )
    train_groups, val_groups = train_test_split(
        train_val_groups,
        test_size=0.15 / 0.85,
        stratify=train_val_groups["dx"],
        random_state=seed,
    )

    split_groups = {
        "train": set(train_groups["lesion_id"]),
        "val": set(val_groups["lesion_id"]),
        "test": set(test_groups["lesion_id"]),
    }
    if split_groups["train"].intersection(split_groups["val"]):
        raise RuntimeError("Leakage detected: train and validation lesion IDs overlap")
    if split_groups["train"].intersection(split_groups["test"]):
        raise RuntimeError("Leakage detected: train and test lesion IDs overlap")
    if split_groups["val"].intersection(split_groups["test"]):
        raise RuntimeError("Leakage detected: validation and test lesion IDs overlap")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split_name, lesion_ids in split_groups.items():
        frame = metadata[metadata["lesion_id"].isin(lesion_ids)].copy()
        path = output / f"{split_name}.csv"
        frame.to_csv(path, index=False)
        outputs[split_name] = path
        print(f"{split_name}: {len(frame)} rows, {len(lesion_ids)} lesion_ids")

    print(
        "Disjoint lesion_id sets:",
        len(split_groups["train"]),
        len(split_groups["val"]),
        len(split_groups["test"]),
    )
    return outputs
