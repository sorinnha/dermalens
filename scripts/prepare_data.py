import argparse
import hashlib
import json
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
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = None
    incompatible_manifest = False
    incomplete_manifest = False
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            incompatible_manifest = manifest.get("policy") != cache_policy(config)
            incomplete_manifest = manifest.get("complete") is not True
        except Exception:
            manifest = None
            incompatible_manifest = True
    else:
        incompatible_manifest = True
        incomplete_manifest = True

    stale_entries = []
    manifest_entries = manifest.get("images", {}) if isinstance(manifest, dict) else {}
    source_dirs = [Path(path) for path in config["data"].get("image_dirs", [])]
    for image_id in metadata_ids:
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
        entry = manifest_entries.get(image_id, {})
        if entry:
            if entry.get("cache_sha256") != sha256_file(cached):
                stale_entries.append((image_id, "cached file changed"))
            source = next(
                (
                    path
                    for directory in source_dirs
                    for path in [directory / f"{image_id}.jpg"]
                    if path.exists()
                ),
                None,
            )
            if source is not None and entry.get("source_sha256") != sha256_file(source):
                stale_entries.append((image_id, "source file changed"))

    result = {
        "metadata_images": len(metadata_ids),
        "missing": missing_files,
        "wrong_dimensions": wrong_dimensions,
        "corrupted": corrupted,
        "stale_entries": stale_entries,
        "incompatible_manifest": incompatible_manifest,
        "incomplete_manifest": incomplete_manifest,
        "complete": (
            not missing_files
            and not wrong_dimensions
            and not corrupted
            and not stale_entries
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
            f"{len(stale_entries)} stale"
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
            if existing.get("policy") == policy:
                manifest = existing
                if not isinstance(manifest.get("images"), dict):
                    manifest["images"] = {}
        except Exception:
            manifest = {"policy": policy, "complete": False, "images": {}}
    entries = manifest.setdefault("images", {})
    count = 0
    for image_id in sorted(metadata_ids):
        if limit is not None and count >= limit:
            break
        source = sources[image_id]
        destination = cache_dir / f"{image_id}.jpg"
        source_fingerprint = sha256_file(source)
        reusable = False
        if destination.exists():
            entry = entries.get(image_id, {})
            valid, _ = validate_cached_jpeg(destination, (size, size))
            reusable = (
                valid
                and entry.get("source_sha256") == source_fingerprint
                and entry.get("cache_sha256") == sha256_file(destination)
                and entry.get("size") == [size, size]
            )
        if reusable:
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
        count += 1
        manifest["complete"] = False
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    manifest["complete"] = (
        limit is None
        and len(entries) == len(metadata_ids)
        and set(entries).issuperset(metadata_ids)
    )
    if manifest["complete"]:
        verified = []
        for image_id in sorted(metadata_ids):
            destination = cache_dir / f"{image_id}.jpg"
            valid, _ = validate_cached_jpeg(destination, (size, size))
            if valid:
                verified.append(image_id)
        manifest["complete"] = len(verified) == len(metadata_ids)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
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
        verify_cache(config, require_complete=True)
        print("Cache verification passed.")


if __name__ == "__main__":
    main()
