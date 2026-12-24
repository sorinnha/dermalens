import csv
import json
import shutil
import tempfile
import unittest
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
        rows = list(csv.DictReader(split_path.open("r", newline="", encoding="utf-8")))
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
        rows = list(csv.DictReader(self.metadata.open("r", newline="", encoding="utf-8")))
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
        rows = list(csv.DictReader(split_path.open("r", newline="", encoding="utf-8")))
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

    def test_24_cache_completeness_verification_works(self):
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
        config = {"data": {"metadata_csv": str(metadata), "cache_dir": str(cache), "cache_size": 256}}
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

class Phase1SourceEDATest(unittest.TestCase):
    def test_26_training_eda_does_not_load_test_data(self):
        source = Path(__file__).resolve().parents[1] / "scripts" / "run_eda.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn("train.csv", text)
        self.assertNotIn("pd.read_csv(metadata_path)", text)


if __name__ == "__main__":
    unittest.main()
