import csv
import json
import math
import os
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from src.data.splits import (
    CLASS_NAMES,
    file_fingerprint,
    metadata_fingerprint,
    prepare_stratified_group_splits,
    reuse_or_create_splits,
    validate_metadata,
    verify_splits,
)


try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import sklearn
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import matplotlib
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class Phase1SplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.metadata = self.root / "HAM10000_metadata.csv"
        self.splits = self.root / "splits"
        self.write_metadata(self.metadata)

    def tearDown(self):
        self.temp.cleanup()

    def write_metadata(self, path, reorder=False):
        rows = []
        for lesion_number in range(280):
            lesion_id = f"lesion_{lesion_number:03d}"
            diagnosis = CLASS_NAMES[lesion_number % len(CLASS_NAMES)]
            for image_number in range(2):
                rows.append({
                    "image_id": f"{lesion_id}_image_{image_number}",
                    "lesion_id": lesion_id,
                    "dx": diagnosis,
                    "age": str(30 + lesion_number % 50),
                    "sex": "male" if lesion_number % 2 else "female",
                    "localization": "back",
                })
        if reorder:
            rows.reverse()
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def generate(self, train=0.70, val=0.15, test=0.15):
        return reuse_or_create_splits(
            self.metadata,
            self.splits,
            seed=42,
            train_fraction=train,
            val_fraction=val,
            test_fraction=test,
            class_names=CLASS_NAMES,
        )

    def memberships(self):
        result = {}
        for split_name in ("train", "val", "test"):
            with (self.splits / f"{split_name}.csv").open("r", newline="", encoding="utf-8") as handle:
                result[split_name] = {
                    row["lesion_id"]
                    for row in csv.DictReader(handle)
                }
        return result

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_01_valid_seven_class_grouped_split(self):
        paths = self.generate()
        self.assertEqual(set(paths), {"train", "val", "test"})
        verify_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_02_no_train_validation_overlap(self):
        self.generate()
        memberships = self.memberships()
        self.assertFalse(memberships["train"].intersection(memberships["val"]))

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_03_no_train_test_overlap(self):
        self.generate()
        memberships = self.memberships()
        self.assertFalse(memberships["train"].intersection(memberships["test"]))

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_04_no_validation_test_overlap(self):
        self.generate()
        memberships = self.memberships()
        self.assertFalse(memberships["val"].intersection(memberships["test"]))

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_05_repeated_execution_identical_memberships(self):
        self.generate()
        first = self.memberships()
        reuse_or_create_splits(
            self.metadata, self.splits, seed=42,
            train_fraction=0.70, val_fraction=0.15, test_fraction=0.15,
            class_names=CLASS_NAMES,
        )
        self.assertEqual(first, self.memberships())

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_06_reordered_metadata_identical_memberships(self):
        self.generate()
        first = self.memberships()
        reordered = self.root / "reordered.csv"
        self.write_metadata(reordered, reorder=True)
        second_root = self.root / "second"
        second_root.mkdir()
        reuse_or_create_splits(
            reordered, second_root,
            seed=42, train_fraction=0.70, val_fraction=0.15,
            test_fraction=0.15, class_names=CLASS_NAMES,
        )
        second = {}
        for split_name in ("train", "val", "test"):
            with (second_root / f"{split_name}.csv").open("r", newline="", encoding="utf-8") as handle:
                second[split_name] = {
                    row["lesion_id"] for row in csv.DictReader(handle)
                }
        self.assertEqual(first, second)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_07_existing_split_files_reused_without_overwriting(self):
        self.generate()
        contents = {
            name: (self.splits / f"{name}.csv").read_bytes()
            for name in ("train", "val", "test")
        }
        reuse_or_create_splits(
            self.metadata, self.splits, seed=42,
            train_fraction=0.70, val_fraction=0.15, test_fraction=0.15,
            class_names=CLASS_NAMES,
        )
        for name, content in contents.items():
            self.assertEqual(content, (self.splits / f"{name}.csv").read_bytes())

    def test_08_missing_lesion_id_rejected(self):
        bad = self.root / "bad.csv"
        rows = [{"image_id": "a", "dx": "nv"}]
        with bad.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=["image_id", "dx"]).writeheader()
            csv.DictWriter(handle, fieldnames=["image_id", "dx"]).writerows(rows)
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_09_missing_image_id_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "", "lesion_id": "l1", "dx": "nv"})
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_10_missing_dx_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": ""})
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_11_empty_identifiers_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "  ", "lesion_id": "l1", "dx": "nv"})
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_12_duplicate_image_ids_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerows([
                {"image_id": "i1", "lesion_id": "l1", "dx": "nv"},
                {"image_id": "i1", "lesion_id": "l1", "dx": "nv"},
            ])
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_13_conflicting_diagnoses_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerows([
                {"image_id": "i1", "lesion_id": "l1", "dx": "nv"},
                {"image_id": "i2", "lesion_id": "l1", "dx": "mel"},
            ])
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_14_unknown_classes_rejected(self):
        bad = self.root / "bad.csv"
        with bad.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "unknown"})
        with self.assertRaises(ValueError):
            validate_metadata(bad)

    def test_15_invalid_split_fractions_rejected(self):
        with self.assertRaises(ValueError):
            reuse_or_create_splits(
                self.metadata, self.splits,
                train_fraction=0.6, val_fraction=0.3, test_fraction=0.2,
                class_names=CLASS_NAMES,
            )

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_16_incomplete_saved_split_set_rejected(self):
        self.generate()
        (self.splits / "val.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(
                self.metadata, self.splits, seed=42,
                train_fraction=0.70, val_fraction=0.15, test_fraction=0.15,
                class_names=CLASS_NAMES,
            )

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_17_modified_split_membership_detected(self):
        self.generate()
        split_path = self.splits / "train.csv"
        with split_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows.pop()
        with split_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):
            verify_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_18_missing_source_metadata_rows_detected(self):
        self.generate()
        with self.metadata.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows.pop()
        with self.metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):
            verify_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_19_tampered_image_to_lesion_mapping_detected(self):
        self.generate()
        split_path = self.splits / "train.csv"
        with split_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows[0]["lesion_id"] = "tampered-lesion"
        with split_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = json.loads((self.splits / "split_manifest.json").read_text())
        manifest["split_files"]["train"]["fingerprint"] = file_fingerprint(split_path)
        manifest["split_files"]["train"]["lesion_count"] = len(
            {row["lesion_id"] for row in rows}
        )
        (self.splits / "split_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            verify_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_20_changed_split_configuration_detected(self):
        self.generate()
        with self.assertRaises(ValueError):
            verify_splits(
                self.metadata, self.splits,
                train_fraction=0.60, val_fraction=0.20, test_fraction=0.20,
                class_names=CLASS_NAMES,
            )

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_21_changed_metadata_detected(self):
        self.generate()
        bad = self.root / "changed.csv"
        shutil.copyfile(self.metadata, bad)
        with bad.open("a", encoding="utf-8") as handle:
            handle.write("extra_image,extra_lesion,nv,40,female,back\n")
        with self.assertRaises(ValueError):
            verify_splits(bad, self.splits, class_names=CLASS_NAMES)

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_22_custom_60_20_20_split_fractions_work(self):
        self.generate(train=0.60, val=0.20, test=0.20)
        verify_splits(
            self.metadata, self.splits,
            train_fraction=0.60, val_fraction=0.20, test_fraction=0.20,
            class_names=CLASS_NAMES,
        )

    @unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
    def test_23_all_source_images_represented_exactly_once(self):
        self.generate()
        original = validate_metadata(self.metadata)
        seen = set()
        for split_name in ("train", "val", "test"):
            with (self.splits / f"{split_name}.csv").open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                self.assertNotIn(row["image_id"], seen)
                seen.add(row["image_id"])
        self.assertEqual(seen, set(original))


@unittest.skipUnless(PIL_AVAILABLE, "Pillow is required")
class Phase1CacheAndEDATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.root if hasattr(self, "root") else self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_metadata_rows(self, path, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerows(rows)

    def test_24_cache_completeness_verification_works(self):
        from scripts.prepare_data import cache_images, verify_cache

        root = Path(self.temp.name)
        metadata = root / "metadata.csv"
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        cache.mkdir()
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "white").save(source / "i1.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        cache_images(config)
        result = verify_cache(config, require_complete=True)
        self.assertTrue(result["complete"])

    def test_25_partial_caches_cannot_be_used_for_full_training(self):
        from scripts.prepare_data import cache_images, verify_cache

        root = Path(self.temp.name)
        source = root / "source"
        source.mkdir()
        cache = root / "images_256"
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            for index in range(3):
                writer.writerow({
                    "image_id": f"i{index}",
                    "lesion_id": f"l{index}",
                    "dx": "nv",
                })
        for index in range(3):
            Image.new("RGB", (300, 300), "white").save(source / f"i{index}.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        cache_images(config, limit=1)
        result = verify_cache(config, require_complete=False)
        self.assertFalse(result["complete"])

    def test_truncated_jpeg_is_corrupted(self):
        from scripts.prepare_data import validate_cached_jpeg

        root = Path(self.temp.name)
        valid = root / "valid.jpg"
        truncated = root / "truncated.jpg"
        Image.new("RGB", (256, 256), "red").save(valid)
        data = valid.read_bytes()
        truncated.write_bytes(data[:-200])
        valid_result = validate_cached_jpeg(valid, (256, 256))
        truncated_result = validate_cached_jpeg(truncated, (256, 256))
        self.assertTrue(valid_result[0])
        self.assertFalse(truncated_result[0])

    def test_random_bytes_and_wrong_dimensions_are_rejected(self):
        from scripts.prepare_data import validate_cached_jpeg

        root = Path(self.temp.name)
        random_file = root / "random.jpg"
        wrong = root / "wrong.jpg"
        random_file.write_bytes(os.urandom(128))
        Image.new("RGB", (128, 128), "blue").save(wrong)
        self.assertFalse(validate_cached_jpeg(random_file, (256, 256))[0])
        self.assertFalse(validate_cached_jpeg(wrong, (256, 256))[0])

    def test_corrupted_cache_is_repaired_from_valid_source(self):
        from scripts.prepare_data import cache_images, verify_cache

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "red").save(source / "i1.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        cache_images(config)
        cached = cache / "i1.jpg"
        cached.write_bytes(cached.read_bytes()[:-200])
        cache_images(config)
        result = verify_cache(config, require_complete=True)
        self.assertTrue(result["complete"])

    def test_changed_source_invalidates_cached_image(self):
        from scripts.prepare_data import cache_images, sha256_file, verify_cache

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "red").save(source / "i1.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        cache_images(config)
        cached = cache / "i1.jpg"
        manifest_path = cache / "cache_manifest.json"
        initial_entry = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]["i1"]
        initial_source_fingerprint = sha256_file(source / "i1.jpg")
        initial_cache_fingerprint = sha256_file(cached)
        with Image.open(cached) as cached_red:
            red_pixel = cached_red.convert("RGB").getpixel((0, 0))
        Image.new("RGB", (300, 300), "blue").save(source / "i1.jpg")
        changed_source_fingerprint = sha256_file(source / "i1.jpg")
        cache_images(config)
        with Image.open(cached) as repaired:
            blue_pixel = repaired.convert("RGB").getpixel((0, 0))
        changed_cache_fingerprint = sha256_file(cached)
        changed_entry = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]["i1"]
        self.assertGreaterEqual(red_pixel[0], 245)
        self.assertLess(red_pixel[1], 10)
        self.assertLess(red_pixel[2], 10)
        self.assertGreaterEqual(blue_pixel[2], 245)
        self.assertLess(blue_pixel[0], 10)
        self.assertLess(blue_pixel[1], 10)
        self.assertNotEqual(red_pixel, blue_pixel)
        self.assertNotEqual(initial_source_fingerprint, changed_source_fingerprint)
        self.assertNotEqual(initial_cache_fingerprint, changed_cache_fingerprint)
        self.assertNotEqual(initial_entry["source_sha256"], changed_entry["source_sha256"])
        self.assertNotEqual(initial_entry["cache_sha256"], changed_entry["cache_sha256"])
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_missing_or_incompatible_cache_manifest_is_incomplete(self):
        from scripts.prepare_data import verify_cache

        root = Path(self.temp.name)
        metadata = root / "metadata.csv"
        cache = root / "images_256"
        cache.mkdir()
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (256, 256), "white").save(cache / "i1.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        result = verify_cache(config, require_complete=False)
        self.assertFalse(result["complete"])
        self.assertTrue(result["incompatible_manifest"])

    def create_cache_fixture(self, image_ids=("i1",)):
        from scripts.prepare_data import cache_images

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir(exist_ok=True)
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            for index, image_id in enumerate(image_ids):
                writer.writerow({
                    "image_id": image_id,
                    "lesion_id": f"l{index}",
                    "dx": "nv",
                })
        for image_id in image_ids:
            Image.new("RGB", (300, 300), "red").save(source / f"{image_id}.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 256,
            }
        }
        cache_images(config)
        return root, source, cache, metadata, config

    def assert_manifest_mutation_is_rejected(self, mutation):
        from scripts.prepare_data import verify_cache

        self.temp.cleanup()
        self.temp = tempfile.TemporaryDirectory()
        _, _, cache, _, config = self.create_cache_fixture()
        manifest_path = cache / "cache_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mutation(manifest)
        manifest["complete"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = verify_cache(config, require_complete=False)
        self.assertFalse(result["complete"])
        with self.assertRaises(RuntimeError):
            verify_cache(config, require_complete=True)

    def test_missing_individual_manifest_entry_is_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest["images"].pop("i1")
        )

    def test_empty_individual_manifest_entry_is_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest["images"].update({"i1": {}})
        )

    def test_missing_cached_image_fingerprint_is_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest["images"]["i1"].pop("cache_sha256")
        )

    def test_missing_source_image_fingerprint_is_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest["images"]["i1"].pop("source_sha256")
        )

    def test_incorrect_manifest_dimensions_are_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest["images"]["i1"].update({"size": [128, 128]})
        )

    def test_malformed_images_dictionary_is_rejected(self):
        self.assert_manifest_mutation_is_rejected(
            lambda manifest: manifest.update({"images": []})
        )

    def test_valid_replacement_jpeg_without_manifest_entry_is_rejected(self):
        from scripts.prepare_data import verify_cache

        _, _, cache, _, config = self.create_cache_fixture()
        manifest_path = cache / "cache_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["images"].pop("i1")
        manifest["complete"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        Image.new("RGB", (256, 256), "blue").save(cache / "i1.jpg")
        result = verify_cache(config, require_complete=False)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_manifest_entries"], ["i1"])

    def test_complete_valid_manifest_passes_verification(self):
        from scripts.prepare_data import verify_cache

        _, _, _, _, config = self.create_cache_fixture()
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_metadata_removal_prunes_obsolete_manifest_entries(self):
        from scripts.prepare_data import cache_images, verify_cache

        _, _, cache, metadata, config = self.create_cache_fixture(("i1", "i2"))
        self.write_metadata_rows(
            metadata,
            [{"image_id": "i1", "lesion_id": "l0", "dx": "nv"}],
        )
        cache_images(config)
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["images"]), {"i1"})
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_metadata_addition_builds_new_manifest_entry(self):
        from scripts.prepare_data import cache_images, verify_cache

        _, source, cache, metadata, config = self.create_cache_fixture(("i1",))
        Image.new("RGB", (300, 300), "blue").save(source / "i2.jpg")
        self.write_metadata_rows(metadata, [
            {"image_id": "i1", "lesion_id": "l0", "dx": "nv"},
            {"image_id": "i2", "lesion_id": "l1", "dx": "nv"},
        ])
        cache_images(config)
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["images"]), {"i1", "i2"})
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_metadata_image_replacement_prunes_and_rebuilds(self):
        from scripts.prepare_data import cache_images, verify_cache

        _, source, cache, metadata, config = self.create_cache_fixture(("i1",))
        Image.new("RGB", (300, 300), "blue").save(source / "i2.jpg")
        self.write_metadata_rows(
            metadata,
            [{"image_id": "i2", "lesion_id": "l2", "dx": "nv"}],
        )
        cache_images(config)
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["images"]), {"i2"})
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_repeated_preparation_after_metadata_changes_stays_consistent(self):
        from scripts.prepare_data import cache_images, verify_cache

        _, _, cache, metadata, config = self.create_cache_fixture(("i1", "i2"))
        self.write_metadata_rows(
            metadata,
            [{"image_id": "i2", "lesion_id": "l1", "dx": "nv"}],
        )
        cache_images(config)
        cache_images(config)
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["images"]), {"i2"})
        self.assertTrue(verify_cache(config, require_complete=True)["complete"])

    def test_periodic_manifest_writes_are_batched_and_final_is_complete(self):
        from scripts.prepare_data import cache_images, write_cache_manifest

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        image_ids = [f"i{index:03d}" for index in range(205)]
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerows({
                "image_id": image_id,
                "lesion_id": f"l{index}",
                "dx": "nv",
            } for index, image_id in enumerate(image_ids))
        for image_id in image_ids:
            Image.new("RGB", (16, 16), "green").save(source / f"{image_id}.jpg")
        config = {
            "data": {
                "metadata_csv": str(metadata),
                "image_dirs": [str(source)],
                "cache_dir": str(cache),
                "cache_size": 16,
            }
        }
        with mock.patch(
            "scripts.prepare_data.write_cache_manifest",
            wraps=write_cache_manifest,
        ) as writer:
            cache_images(config)
        self.assertLess(writer.call_count, len(image_ids))
        self.assertGreaterEqual(writer.call_count, 4)
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["complete"])
        self.assertEqual(set(manifest["images"]), set(image_ids))

    def test_interrupted_preparation_recovers_on_next_run(self):
        from scripts.prepare_data import cache_images

        root, source, cache, _, config = self.create_cache_fixture(("i1", "i2"))
        manifest_path = cache / "cache_manifest.json"
        (cache / "i2.jpg").write_bytes(b"corrupted cache entry")
        original_open = Image.open

        def fail_second_source(path, *args, **kwargs):
            if Path(path) == source / "i2.jpg":
                raise OSError("simulated interrupted source read")
            return original_open(path, *args, **kwargs)

        with mock.patch("PIL.Image.open", side_effect=fail_second_source):
            with self.assertRaises(RuntimeError):
                cache_images(config)
        interrupted = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(interrupted["complete"])
        cache_images(config)
        recovered = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(recovered["complete"])

    def test_atomic_manifest_write_preserves_previous_file_on_failure(self):
        from scripts.prepare_data import write_cache_manifest

        root = Path(self.temp.name)
        manifest_path = root / "cache_manifest.json"
        manifest_path.write_text('{"complete": true}', encoding="utf-8")
        with mock.patch("scripts.prepare_data.json.dump", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                write_cache_manifest(manifest_path, {"complete": False})
        self.assertEqual(manifest_path.read_text(encoding="utf-8"), '{"complete": true}')

    def test_changed_cache_resolution_invalidates_manifest(self):
        from scripts.prepare_data import cache_images, verify_cache

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "white").save(source / "i1.jpg")
        config = {"data": {"metadata_csv": str(metadata), "image_dirs": [str(source)], "cache_dir": str(cache), "cache_size": 256}}
        cache_images(config)
        config["data"]["cache_size"] = 128
        cache_images(config)
        with Image.open(cache / "i1.jpg") as resized:
            self.assertEqual(resized.size, (128, 128))
        self.assertTrue(verify_cache(config, require_complete=False)["complete"])

    def test_changed_preprocessing_policy_invalidates_manifest(self):
        from scripts.prepare_data import cache_images

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "white").save(source / "i1.jpg")
        config = {"data": {"metadata_csv": str(metadata), "image_dirs": [str(source)], "cache_dir": str(cache), "cache_size": 256}}
        cache_images(config)
        manifest_path = cache / "cache_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["policy"]["preprocessing"] = "convert_rgb_v2"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        cache_images(config)
        rewritten = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(rewritten["policy"]["preprocessing"], "convert_rgb_v1")

    def test_unchanged_valid_cache_is_reused(self):
        from scripts.prepare_data import cache_images

        root = Path(self.temp.name)
        source = root / "source"
        cache = root / "images_256"
        source.mkdir()
        metadata = root / "metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        Image.new("RGB", (300, 300), "green").save(source / "i1.jpg")
        config = {"data": {"metadata_csv": str(metadata), "image_dirs": [str(source)], "cache_dir": str(cache), "cache_size": 256}}
        cache_images(config)
        cached = cache / "i1.jpg"
        original_bytes = cached.read_bytes()
        cache_images(config)
        self.assertEqual(cached.read_bytes(), original_bytes)

class Phase1SourceEDATest(unittest.TestCase):
    def test_26_training_eda_does_not_load_test_data(self):
        source = Path(__file__).resolve().parents[1] / "scripts" / "run_eda.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn("train.csv", text)
        self.assertNotIn("pd.read_csv(metadata_path)", text)


@unittest.skipUnless(PANDAS_AVAILABLE and MATPLOTLIB_AVAILABLE, "pandas and matplotlib are required")
class Phase11EDABehaviorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_metadata_raises_clear_error(self):
        from scripts.run_eda import main

        with mock.patch(
            "sys.argv",
            ["run_eda.py", "--root", str(self.root), "--output-dir", str(self.root / "reports")],
        ):
            with self.assertRaises(FileNotFoundError):
                main()

    def test_missing_training_split_raises_clear_error(self):
        from scripts.run_eda import main

        metadata = self.root / "HAM10000_metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerow({"image_id": "i1", "lesion_id": "l1", "dx": "nv"})
        with mock.patch(
            "sys.argv",
            ["run_eda.py", "--root", str(self.root), "--output-dir", str(self.root / "reports")],
        ):
            with self.assertRaises(FileNotFoundError):
                main()

    def test_eda_reads_only_training_rows_in_statistics(self):
        import pandas as pd

        train = self.root / "splits"
        train.mkdir()
        metadata = self.root / "HAM10000_metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx", "age", "sex", "localization"])
            writer.writeheader()
            writer.writerow({"image_id": "train_i", "lesion_id": "train_l", "dx": "nv", "age": "30", "sex": "female", "localization": "back"})
        train_rows = [{
            "image_id": "train_i",
            "lesion_id": "train_l",
            "dx": "nv",
            "age": "30",
            "sex": "female",
            "localization": "back",
        }]
        test_rows = [{
            "image_id": "test_i",
            "lesion_id": "test_l",
            "dx": "mel",
            "age": "90",
            "sex": "male",
            "localization": "face",
        }]
        train_frame = pd.DataFrame(train_rows)
        train_frame.to_csv(train / "train.csv", index=False)
        pd.DataFrame(test_rows).to_csv(train / "test.csv", index=False)

        cache = self.root / "images_256"
        cache.mkdir()
        if PIL_AVAILABLE:
            Image.new("RGB", (256, 256), "white").save(cache / "train_i.jpg")
        else:
            return

        config_path = self.root / "eda.yaml"
        config_path.write_text(
            "seed: 42\n"
            "class_names: [akiec, bcc, bkl, df, mel, nv, vasc]\n"
            "data:\n"
            "  metadata_csv: HAM10000_metadata.csv\n"
            "  image_dirs: [HAM10000_images_part_1]\n"
            "  cache_dir: images_256\n"
            "  split_dir: splits\n",
            encoding="utf-8",
        )
        from scripts.run_eda import main

        with mock.patch(
            "sys.argv",
            [
                "run_eda.py",
                "--root", str(self.root),
                "--config", str(config_path),
                "--output-dir", str(self.root / "reports"),
            ],
        ):
            main()
        summary = json.loads((self.root / "reports" / "eda_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["sex"]["female"], 1)
        self.assertNotIn("male", summary["sex"])


class Phase11MetadataAndClassTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_metadata(self, classes):
        path = self.root / "metadata.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            for index, diagnosis in enumerate(classes):
                writer.writerow({
                    "image_id": f"i{index}",
                    "lesion_id": f"l{index}",
                    "dx": diagnosis,
                })
        return path

    def test_valid_alternate_class_order(self):
        alternate = ["nv", "mel", "bcc", "vasc", "df", "bkl", "akiec"]
        path = self.write_metadata(alternate)
        validate_metadata(path, alternate)

    def test_duplicate_melanoma_class_rejected(self):
        duplicate = ["akiec", "bcc", "bkl", "df", "mel", "mel", "vasc"]
        path = self.write_metadata(duplicate)
        with self.assertRaises(ValueError):
            validate_metadata(path, duplicate)

    def test_missing_class_rejected(self):
        missing = ["akiec", "bcc", "bkl", "df", "mel", "nv"]
        path = self.write_metadata(missing)
        with self.assertRaises(ValueError):
            validate_metadata(path, missing)

    def test_unknown_class_rejected(self):
        unknown = ["akiec", "bcc", "bkl", "df", "mel", "nv", "other"]
        path = self.write_metadata(unknown)
        with self.assertRaises(ValueError):
            validate_metadata(path, unknown)

    def test_nan_fraction_rejected(self):
        with self.assertRaises(ValueError):
            from src.data.splits import validate_split_fractions
            validate_split_fractions(math.nan, 0.15, 0.15)

    def test_infinite_fraction_rejected(self):
        with self.assertRaises(ValueError):
            from src.data.splits import validate_split_fractions
            validate_split_fractions(math.inf, 0.0, 0.0)


class Phase11PathTests(unittest.TestCase):
    def setUp(self):
        self.project = Path("/tmp/dermalens-path-test")
        self.config = {
            "data": {
                "metadata_csv": "data/custom/nested/HAM10000_metadata.csv",
                "image_dirs": ["data/custom/images_part_1", "data/custom/images_part_2"],
                "cache_dir": "data/custom/cache",
                "split_dir": "data/custom/splits",
            }
        }

    def test_nested_relative_metadata_preserved(self):
        from src.utils.paths import resolve_project_paths
        resolved = resolve_project_paths(self.project, self.config)
        self.assertEqual(
            resolved["data"]["metadata_csv"],
            str(self.project / "data/custom/nested/HAM10000_metadata.csv"),
        )

    def test_absolute_metadata_preserved(self):
        from src.utils.paths import resolve_project_paths
        absolute = "/var/data/test.csv"
        config = {"data": {"metadata_csv": absolute}}
        resolved = resolve_project_paths(self.project, config)
        self.assertEqual(resolved["data"]["metadata_csv"], absolute)

    def test_custom_cache_split_and_image_paths(self):
        from src.utils.paths import resolve_project_paths
        resolved = resolve_project_paths(self.project, self.config)
        self.assertEqual(
            resolved["data"]["cache_dir"],
            str(self.project / "data/custom/cache"),
        )
        self.assertEqual(
            resolved["data"]["split_dir"],
            str(self.project / "data/custom/splits"),
        )
        self.assertEqual(
            resolved["data"]["image_dirs"][1],
            str(self.project / "data/custom/images_part_2"),
        )

    def test_data_root_override_preserves_nested_directories(self):
        from src.utils.paths import resolve_project_paths
        resolved = resolve_project_paths(
            self.project,
            self.config,
            data_root="/mnt/ham",
        )
        self.assertEqual(
            resolved["data"]["metadata_csv"],
            "/mnt/ham/custom/nested/HAM10000_metadata.csv",
        )
        self.assertEqual(
            resolved["data"]["cache_dir"],
            "/mnt/ham/custom/cache",
        )
        self.assertEqual(
            resolved["data"]["split_dir"],
            "/mnt/ham/custom/splits",
        )

    def test_default_paths(self):
        from src.utils.paths import resolve_project_paths
        config = {
            "data": {
                "metadata_csv": "data/HAM10000_metadata.csv",
                "image_dirs": ["data/HAM10000_images_part_1"],
                "cache_dir": "data/images_256",
                "split_dir": "data/splits",
            }
        }
        resolved = resolve_project_paths("/repo", config)
        self.assertEqual(resolved["data"]["metadata_csv"], "/repo/data/HAM10000_metadata.csv")


@unittest.skipUnless(PANDAS_AVAILABLE and SKLEARN_AVAILABLE, "pandas and scikit-learn are required")
class Phase11OrphanManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.metadata = self.root / "metadata.csv"
        self.splits = self.root / "splits"
        rows = []
        for lesion_number in range(280):
            diagnosis = CLASS_NAMES[lesion_number % 7]
            for image_number in range(2):
                rows.append({
                    "image_id": f"i{lesion_number}_{image_number}",
                    "lesion_id": f"l{lesion_number}",
                    "dx": diagnosis,
                })
        with self.metadata.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "lesion_id", "dx"])
            writer.writeheader()
            writer.writerows(rows)

    def tearDown(self):
        self.temp.cleanup()

    def generate(self, seed=42):
        reuse_or_create_splits(
            self.metadata,
            self.splits,
            seed=seed,
            train_fraction=0.70,
            val_fraction=0.15,
            test_fraction=0.15,
            class_names=CLASS_NAMES,
        )

    def test_manifest_only_is_rejected(self):
        self.generate()
        for name in ("train", "val", "test"):
            (self.splits / f"{name}.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(
                self.metadata, self.splits, seed=43,
                class_names=CLASS_NAMES,
            )

    def test_only_one_csv_is_rejected(self):
        self.splits.mkdir()
        (self.splits / "train.csv").write_text("image_id,lesion_id,dx\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    def test_two_csvs_without_manifest_are_rejected(self):
        self.splits.mkdir()
        (self.splits / "train.csv").write_text("image_id,lesion_id,dx\n", encoding="utf-8")
        (self.splits / "val.csv").write_text("image_id,lesion_id,dx\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    def test_all_csvs_without_manifest_are_rejected(self):
        self.generate()
        (self.splits / "split_manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(self.metadata, self.splits, class_names=CLASS_NAMES)

    def test_changed_seed_with_orphan_manifest_rejected(self):
        self.generate(seed=42)
        for name in ("train", "val", "test"):
            (self.splits / f"{name}.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            reuse_or_create_splits(
                self.metadata, self.splits, seed=43,
                class_names=CLASS_NAMES,
            )

    def test_explicit_regeneration_works(self):
        self.generate(seed=42)
        for name in ("train", "val", "test"):
            (self.splits / f"{name}.csv").unlink()
        reuse_or_create_splits(
            self.metadata, self.splits, seed=43,
            class_names=CLASS_NAMES, regenerate=True,
        )
        verify_splits(
            self.metadata, self.splits, seed=43,
            class_names=CLASS_NAMES,
        )


if __name__ == "__main__":
    unittest.main()
