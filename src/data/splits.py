import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Sequence


CLASS_NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
SPLIT_FORMAT_VERSION = 2


def validate_metadata(
    metadata_csv: str | Path,
    class_names: Iterable[str] = CLASS_NAMES,
) -> Dict[str, dict]:
    path = Path(metadata_csv)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    names = list(class_names)
    if len(names) != 7:
        raise ValueError("Configured classes must contain exactly seven entries")
    if len(set(names)) != 7:
        raise ValueError("Configured classes must not contain duplicate entries")
    if set(names) != set(CLASS_NAMES):
        raise ValueError(
            "Configured classes must contain exactly the seven HAM10000 classes"
        )

    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "lesion_id", "dx"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Metadata missing required columns: {sorted(missing)}")

        rows = list(reader)
    if not rows:
        raise ValueError("Metadata is empty")

    original = {}
    lesion_diagnoses = {}
    image_ids = set()
    for line_number, row in enumerate(rows, start=2):
        image_id = row["image_id"].strip() if row["image_id"] is not None else ""
        lesion_id = row["lesion_id"].strip() if row["lesion_id"] is not None else ""
        diagnosis = row["dx"].strip() if row["dx"] is not None else ""
        if not image_id:
            raise ValueError(f"Missing or whitespace-only image_id at metadata line {line_number}")
        if not lesion_id:
            raise ValueError(f"Missing or whitespace-only lesion_id at metadata line {line_number}")
        if not diagnosis:
            raise ValueError(f"Missing or whitespace-only dx at metadata line {line_number}")
        if image_id in image_ids:
            raise ValueError(f"Duplicate image_id in metadata: {image_id}")
        if diagnosis not in names:
            raise ValueError(f"Unknown diagnosis {diagnosis!r} for image_id {image_id}")
        image_ids.add(image_id)
        previous = lesion_diagnoses.setdefault(lesion_id, diagnosis)
        if previous != diagnosis:
            raise ValueError(
                f"Conflicting diagnoses for lesion_id {lesion_id}: "
                f"{previous!r} and {diagnosis!r}"
            )
        original[image_id] = {
            "lesion_id": lesion_id,
            "diagnosis": diagnosis,
        }
    return original


def validate_split_fractions(train_fraction: float, val_fraction: float, test_fraction: float) -> None:
    fractions = (train_fraction, val_fraction, test_fraction)
    if any(not isinstance(fraction, (int, float)) for fraction in fractions):
        raise ValueError("Split fractions must be finite numbers")
    if any(not math.isfinite(float(fraction)) for fraction in fractions):
        raise ValueError("Split fractions must be finite numbers")
    if any(fraction <= 0.0 or fraction >= 1.0 for fraction in fractions):
        raise ValueError("Split fractions must be strictly between 0 and 1")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("Train, validation, and test fractions must sum to 1")


def metadata_fingerprint(metadata_csv: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(metadata_csv).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = sorted(reader.fieldnames or [])
        digest.update(json.dumps(fieldnames, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
        for row in sorted(reader, key=lambda item: item["image_id"].strip()):
            canonical = {
                field: (row.get(field).strip() if isinstance(row.get(field), str) else "")
                for field in fieldnames
            }
            digest.update(
                json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
            digest.update(b"\n")
    return digest.hexdigest()


def file_fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_manifest(
    metadata_csv: str | Path,
    output_dir: str | Path,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    class_names: Sequence[str],
) -> dict:
    output = Path(output_dir)
    manifest = {
        "format_version": SPLIT_FORMAT_VERSION,
        "seed": int(seed),
        "split_fractions": {
            "train": float(train_fraction),
            "val": float(val_fraction),
            "test": float(test_fraction),
        },
        "grouping_column": "lesion_id",
        "class_order": list(class_names),
        "metadata_fingerprint": metadata_fingerprint(metadata_csv),
        "split_files": {},
    }
    for split_name in ("train", "val", "test"):
        split_path = output / f"{split_name}.csv"
        with split_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        manifest["split_files"][split_name] = {
            "filename": split_path.name,
            "fingerprint": file_fingerprint(split_path),
            "image_count": len(rows),
            "lesion_count": len({row["lesion_id"].strip() for row in rows}),
        }
    return manifest


def prepare_stratified_group_splits(
    metadata_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Path]:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    validate_split_fractions(train_fraction, val_fraction, test_fraction)
    validate_metadata(metadata_csv, class_names)
    metadata = pd.read_csv(metadata_csv)
    groups = (
        metadata.groupby("lesion_id", sort=True)
        .agg(dx=("dx", "first"))
        .reset_index()
        .sort_values("lesion_id", kind="stable")
        .reset_index(drop=True)
    )
    train_val_groups, test_groups = train_test_split(
        groups,
        test_size=test_fraction,
        stratify=groups["dx"],
        random_state=seed,
    )
    train_groups, val_groups = train_test_split(
        train_val_groups,
        test_size=val_fraction / (train_fraction + val_fraction),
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

    manifest = split_manifest(
        metadata_csv,
        output,
        seed,
        train_fraction,
        val_fraction,
        test_fraction,
        list(class_names),
    )
    manifest_path = output / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved split manifest: {manifest_path}")

    verify_splits(
        metadata_csv,
        output,
        seed,
        train_fraction,
        val_fraction,
        test_fraction,
        list(class_names),
    )
    print(
        "Disjoint lesion_id sets:",
        len(split_groups["train"]),
        len(split_groups["val"]),
        len(split_groups["test"]),
    )
    return outputs


def verify_splits(
    metadata_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    class_names: Sequence[str] = CLASS_NAMES,
    require_all_classes: bool = True,
) -> Dict[str, dict]:
    validate_split_fractions(train_fraction, val_fraction, test_fraction)
    original = validate_metadata(metadata_csv, class_names)
    output = Path(output_dir)
    manifest_path = output / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing split manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != SPLIT_FORMAT_VERSION:
        raise ValueError(
            f"Split format version mismatch: expected {SPLIT_FORMAT_VERSION}, "
            f"found {manifest.get('format_version')}"
        )
    if int(manifest.get("seed", -1)) != int(seed):
        raise ValueError("Split seed does not match the configured seed")
    fractions = manifest.get("split_fractions", {})
    expected_fractions = {
        "train": float(train_fraction),
        "val": float(val_fraction),
        "test": float(test_fraction),
    }
    if fractions != expected_fractions:
        raise ValueError(
            "Split fractions do not match the manifest. "
            "Use --regenerate-splits deliberately to create new splits."
        )
    if manifest.get("grouping_column") != "lesion_id":
        raise ValueError("Split manifest grouping column is not lesion_id")
    if manifest.get("class_order") != list(class_names):
        raise ValueError("Configured class ordering differs from the split manifest")
    actual_metadata_fingerprint = metadata_fingerprint(metadata_csv)
    if manifest.get("metadata_fingerprint") != actual_metadata_fingerprint:
        raise ValueError(
            "Metadata fingerprint changed. Use --regenerate-splits deliberately "
            "to invalidate and replace the old split set."
        )

    split_rows = {}
    split_lesions = {}
    seen_image_ids = set()
    for split_name in ("train", "val", "test"):
        split_path = output / f"{split_name}.csv"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing saved split file: {split_path}")

        actual_file_fingerprint = file_fingerprint(split_path)
        file_manifest = manifest.get("split_files", {}).get(split_name)
        if file_manifest is None:
            raise ValueError(f"Manifest has no entry for split {split_name}")
        if file_manifest.get("filename") != split_path.name:
            raise ValueError(f"Manifest filename mismatch for split {split_name}")
        if file_manifest.get("fingerprint") != actual_file_fingerprint:
            raise ValueError(
                f"Saved split fingerprint changed for {split_name}.csv"
            )

        with split_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"image_id", "lesion_id", "dx"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{split_name}.csv missing columns: {sorted(missing)}"
                )
            rows = list(reader)
        if not rows:
            raise ValueError(f"{split_name}.csv is empty")

        split_image_ids = set()
        split_rows[split_name] = rows
        split_lesions[split_name] = set()
        split_classes = set()
        for row in rows:
            image_id = row["image_id"].strip()
            lesion_id = row["lesion_id"].strip()
            diagnosis = row["dx"].strip()
            if not image_id or not lesion_id or not diagnosis:
                raise ValueError(
                    f"{split_name}.csv contains an empty image_id, lesion_id, or dx"
                )
            if image_id in split_image_ids:
                raise ValueError(
                    f"Duplicate image ID {image_id} within {split_name}.csv"
                )
            if image_id in seen_image_ids:
                raise ValueError(
                    f"Image ID {image_id} occurs in more than one saved split"
                )
            if image_id not in original:
                raise ValueError(
                    f"Unknown image ID {image_id} introduced in {split_name}.csv"
                )
            if original[image_id]["lesion_id"] != lesion_id:
                raise ValueError(
                    f"Tampered lesion mapping for image ID {image_id}"
                )
            if original[image_id]["diagnosis"] != diagnosis:
                raise ValueError(
                    f"Tampered diagnosis mapping for image ID {image_id}"
                )
            split_image_ids.add(image_id)
            seen_image_ids.add(image_id)
            split_lesions[split_name].add(lesion_id)
            split_classes.add(diagnosis)

        if int(file_manifest.get("image_count", -1)) != len(rows):
            raise ValueError(f"Manifest image count mismatch for {split_name}")
        if int(file_manifest.get("lesion_count", -1)) != len(split_lesions[split_name]):
            raise ValueError(f"Manifest lesion count mismatch for {split_name}")
        if require_all_classes:
            missing_classes = set(class_names).difference(split_classes)
            if missing_classes:
                raise ValueError(
                    f"{split_name}.csv does not contain all HAM10000 classes: "
                    f"{sorted(missing_classes)}"
                )

    original_ids = set(original)
    if seen_image_ids != original_ids:
        missing = sorted(original_ids.difference(seen_image_ids))
        extra = sorted(seen_image_ids.difference(original_ids))
        raise ValueError(
            f"Saved splits do not represent the metadata exactly once "
            f"(missing={missing}, unknown={extra})"
        )

    train_val = split_lesions["train"].intersection(split_lesions["val"])
    train_test = split_lesions["train"].intersection(split_lesions["test"])
    val_test = split_lesions["val"].intersection(split_lesions["test"])
    if train_val:
        raise RuntimeError(f"Leakage: train/validation lesion overlap: {sorted(train_val)}")
    if train_test:
        raise RuntimeError(f"Leakage: train/test lesion overlap: {sorted(train_test)}")
    if val_test:
        raise RuntimeError(f"Leakage: validation/test lesion overlap: {sorted(val_test)}")

    print(
        "Split verification passed:",
        f"{len(seen_image_ids)} images exactly once;",
        f"lesion sets disjoint;",
        f"saved fingerprints valid.",
    )
    return split_rows


def reuse_or_create_splits(
    metadata_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    class_names: Sequence[str] = CLASS_NAMES,
    regenerate: bool = False,
) -> Dict[str, Path]:
    validate_split_fractions(train_fraction, val_fraction, test_fraction)
    validate_metadata(metadata_csv, class_names)
    output = Path(output_dir)
    paths = {name: output / f"{name}.csv" for name in ("train", "val", "test")}
    manifest_path = output / "split_manifest.json"
    existing = [path.exists() for path in paths.values()]
    manifest_exists = manifest_path.exists()
    existing_count = sum(existing) + int(manifest_exists)
    any_existing = existing_count > 0
    all_existing = all(existing) and manifest_exists

    if any_existing and not all_existing and not regenerate:
        existing_names = [path.name for path, present in zip(paths.values(), existing) if present]
        if manifest_exists:
            existing_names.append(manifest_path.name)
        raise FileNotFoundError(
            "Incomplete split set; found " + ", ".join(existing_names) +
            ". Use --regenerate-splits deliberately to replace the complete set."
        )

    if regenerate:
        return prepare_stratified_group_splits(
            metadata_csv,
            output,
            seed,
            train_fraction,
            val_fraction,
            test_fraction,
            class_names,
        )

    if all_existing:
        verify_splits(
            metadata_csv,
            output,
            seed,
            train_fraction,
            val_fraction,
            test_fraction,
            class_names,
        )
        print("Reusing existing verified split files.")
        return paths

    return prepare_stratified_group_splits(
        metadata_csv,
        output,
        seed,
        train_fraction,
        val_fraction,
        test_fraction,
        class_names,
    )
