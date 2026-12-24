import argparse
import hashlib
import json
import os
import sys
import tempfile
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_policy(config) -> dict:
    return {
        "format_version": 1,
        "cache_format": "jpeg",
        "cache_resolution": [int(config["data"]["cache_size"]), int(config["data"]["cache_size"])],
        "resize_interpolation": "LANCZOS",
        "preprocessing": "convert_rgb_v1",
    }


def write_cache_manifest(path: Path, manifest: dict) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def validate_cached_jpeg(path: Path, expected_size: tuple) -> tuple:
    from PIL import Image

    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return False, f"expected JPEG, found {image.format or 'unknown format'}"
            image.load()
            if image.size != expected_size:
                return False, f"wrong dimensions {image.size}, expected {expected_size}"
            if image.mode not in {"RGB", "L"}:
                return False, f"incompatible mode {image.mode}"
            image.convert("RGB")
        return True, None
    except Exception as exc:
        return False, str(exc)


def verify_cache(config, require_complete: bool = True) -> dict:
    import csv
    import re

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
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = None
    incompatible_manifest = False
    incomplete_manifest = False
    manifest_errors = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("manifest root must be a JSON object")
            incompatible_manifest = manifest.get("policy") != cache_policy(config)
            incomplete_manifest = manifest.get("complete") is not True
        except Exception:
            manifest = None
            incompatible_manifest = True
            manifest_errors.append("manifest is malformed or unreadable")
    else:
        incompatible_manifest = True
        incomplete_manifest = True
        manifest_errors.append("cache_manifest.json is missing")

    stale_entries = []
    manifest_entries = manifest.get("images") if isinstance(manifest, dict) else None
    if not isinstance(manifest_entries, dict):
        manifest_entries = {}
        incompatible_manifest = True
        manifest_errors.append("manifest 'images' field must be a JSON object")
    metadata_id_set = set(metadata_ids)
    missing_manifest_entries = sorted(metadata_id_set.difference(manifest_entries))
    obsolete_manifest_entries = sorted(set(manifest_entries).difference(metadata_id_set))
    invalid_manifest_entries = []
    source_dirs = [Path(path) for path in config["data"].get("image_dirs", [])]
    for image_id in metadata_ids:
        entry = manifest_entries.get(image_id)
        if not isinstance(entry, dict):
            invalid_manifest_entries.append((image_id, "missing or non-object entry"))
            continue
        source_fingerprint = entry.get("source_sha256")
        cache_fingerprint = entry.get("cache_sha256")
        dimensions = entry.get("size")
        if not isinstance(source_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", source_fingerprint):
            invalid_manifest_entries.append((image_id, "invalid source_sha256"))
        if not isinstance(cache_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", cache_fingerprint):
            invalid_manifest_entries.append((image_id, "invalid cache_sha256"))
        if dimensions != [cache_size, cache_size]:
            invalid_manifest_entries.append((image_id, "dimensions do not match cache policy"))

        cached = cache_dir / f"{image_id}.jpg"
        if not cached.exists():
            missing_files.append(image_id)
            continue
        valid, diagnostic = validate_cached_jpeg(cached, (cache_size, cache_size))
        if not valid:
            if "wrong dimensions" in diagnostic:
                wrong_dimensions.append((image_id, diagnostic))
            else:
                corrupted.append((image_id, diagnostic))
        if isinstance(cache_fingerprint, str) and re.fullmatch(r"[0-9a-f]{64}", cache_fingerprint):
            if cache_fingerprint != sha256_file(cached):
                stale_entries.append((image_id, "cached file fingerprint mismatch"))
        source = next(
            (
                path
                for directory in source_dirs
                for path in [directory / f"{image_id}.jpg"]
                if path.exists()
            ),
            None,
        )
        if (
            source is not None
            and isinstance(source_fingerprint, str)
            and re.fullmatch(r"[0-9a-f]{64}", source_fingerprint)
            and source_fingerprint != sha256_file(source)
        ):
            stale_entries.append((image_id, "source file fingerprint mismatch"))

    if obsolete_manifest_entries:
        manifest_errors.append(
            f"{len(obsolete_manifest_entries)} obsolete image entries"
        )
    if missing_manifest_entries:
        manifest_errors.append(
            f"{len(missing_manifest_entries)} metadata images lack manifest entries"
        )
    if invalid_manifest_entries:
        manifest_errors.append(
            f"{len(invalid_manifest_entries)} manifest entries are invalid"
        )

    result = {
        "metadata_images": len(metadata_ids),
        "missing": missing_files,
        "wrong_dimensions": wrong_dimensions,
        "corrupted": corrupted,
        "stale_entries": stale_entries,
        "missing_manifest_entries": missing_manifest_entries,
        "invalid_manifest_entries": invalid_manifest_entries,
        "obsolete_manifest_entries": obsolete_manifest_entries,
        "manifest_errors": manifest_errors,
        "incompatible_manifest": incompatible_manifest,
        "incomplete_manifest": incomplete_manifest,
        "complete": (
            not missing_files
            and not wrong_dimensions
            and not corrupted
            and not stale_entries
            and not missing_manifest_entries
            and not invalid_manifest_entries
            and not obsolete_manifest_entries
            and not incompatible_manifest
            and not incomplete_manifest
        ),
    }
    if require_complete and not result["complete"]:
        raise RuntimeError(
            "Cache verification failed: "
            f"{len(missing_files)} missing, "
            f"{len(wrong_dimensions)} wrong dimensions, "
            f"{len(corrupted)} corrupted, "
            f"{len(stale_entries)} stale; "
            f"manifest issues: {manifest_errors[:5]}"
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
    policy = cache_policy(config)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = {"policy": policy, "complete": False, "images": {}}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and existing.get("policy") == policy
                and isinstance(existing.get("images"), dict)
            ):
                manifest = existing
        except Exception:
            pass

    required_ids = set(metadata_ids)
    previous_entries = manifest.get("images", {})
    entries = {
        image_id: entry
        for image_id, entry in previous_entries.items()
        if image_id in required_ids and isinstance(entry, dict)
    }
    manifest = {
        "policy": policy,
        "complete": False,
        "images": entries,
    }
    write_cache_manifest(manifest_path, manifest)

    count = 0
    changed_since_write = 0
    completed_ids = set()
    for image_id in sorted(metadata_ids):
        if limit is not None and count >= limit:
            break
        source = sources[image_id]
        destination = cache_dir / f"{image_id}.jpg"
        source_fingerprint = sha256_file(source)
        entry = entries.get(image_id, {})
        reusable = False
        if destination.exists():
            valid, _ = validate_cached_jpeg(destination, (size, size))
            reusable = (
                isinstance(entry, dict)
                and valid
                and entry.get("source_sha256") == source_fingerprint
                and entry.get("cache_sha256") == sha256_file(destination)
                and entry.get("size") == [size, size]
            )
        if reusable:
            completed_ids.add(image_id)
            count += 1
            continue
        try:
            with Image.open(source) as source_image:
                source_image.load()
                rgb_image = source_image.convert("RGB")
                resized = rgb_image.resize((size, size), Image.Resampling.LANCZOS)
                resized.save(destination, format="JPEG", quality=95)
        except Exception as exc:
            raise RuntimeError(f"Corrupted or unreadable source image {source}: {exc}") from exc
        valid, diagnostic = validate_cached_jpeg(destination, (size, size))
        if not valid:
            raise RuntimeError(
                f"Could not create a valid cache image for {image_id}: {diagnostic}"
            )
        entries[image_id] = {
            "source_sha256": source_fingerprint,
            "cache_sha256": sha256_file(destination),
            "size": [size, size],
        }
        completed_ids.add(image_id)
        count += 1
        changed_since_write += 1
        if changed_since_write >= 100:
            write_cache_manifest(manifest_path, manifest)
            changed_since_write = 0

    manifest["complete"] = (
        limit is None
        and completed_ids == required_ids
        and set(entries) == required_ids
        and all(
            isinstance(entries.get(image_id), dict)
            and entries[image_id].get("size") == [size, size]
            and isinstance(entries[image_id].get("source_sha256"), str)
            and isinstance(entries[image_id].get("cache_sha256"), str)
            for image_id in required_ids
        )
    )
    write_cache_manifest(manifest_path, manifest)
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
    config = resolve_project_paths(
        project_root,
        config,
        data_root=args.data_root,
    )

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
        print("Full cache preparation and validation passed.")


if __name__ == "__main__":
    main()
