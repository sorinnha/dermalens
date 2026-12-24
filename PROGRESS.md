# DermaLens Build Progress

## Done

- Defined repository structure.
- Added the default config with split, augmentation, fair-training, evaluation, and target settings.
- Implemented lesion-ID stratified split generation with disjoint-set verification.
- Implemented cached HAM10000 dataset and train/validation/test transforms.
- Added the custom CNN and model-builder interface for five architectures.
- Added class-weighted CE, focal-loss option, training loop, and validation loop.
- Added per-class metrics, macro/weighted metrics, bootstrap CI, efficiency measurement, temperature scaling, and Grad-CAM code.
- Added the Streamlit app with all three tabs and missing-model handling.
- Added Colab setup/training notebook skeleton.
- Added requirements, README, beginner steps, report placeholders, and .gitignore.
- Added configurable train/validation/test split ratios and class-weighted GPU-safe loss handling.
- Added per-class ROC-AUC and PR-AUC fields plus complete 10-bin reliability diagrams.

## Left

- Run the notebook on Colab and download/access the dataset.
- Train the custom CNN and four transfer-learning models.
- Save actual checkpoints and model configuration.
- Produce all metrics, charts, confusion matrices, ROC/PR curves, reliability diagrams, and Grad-CAM grids.
- Write the final evaluation and slide reports with measured results.
- Export one test image per class to `app/samples/`.
- Run Streamlit locally and verify deployment behavior.
- Add training checkpoints to Google Drive and test disconnect/resume behavior.
- Verify pretrained timm downloads and head/unfreeze logic in Colab.
- Run the bootstrap, reliability, Grad-CAM grid, and chart code on real outputs.
- Confirm that deployed CPU weights remain below 100 MB.
- Complete all per-round experiment-log entries from actual validation decisions.
- Test both PC and Colab execution against the real HAM10000 directory layout.
- Verify each script resolves paths correctly when invoked outside the repository root.

## Untested

- All training and ML dependencies, because installation and downloading are intentionally prohibited.
- Kaggle download and private-repository clone paths in Colab.
- Group split behavior on the real metadata.
- Checkpoint loading and pretrained-model setup.
- Temperature scaling and actual Grad-CAM output.
- Streamlit app with a real trained model.
- CPU latency, model size, and all target metrics.
- Script execution with an installed ML environment, real metadata, and real image cache.
- Warmup/cosine scheduling, WeightedRandomSampler, focal loss, resume behavior, and 3-epoch head training.
- Temperature scaling fitted on validation logits and calibrated test metrics.
- Correct/wrong Grad-CAM grid generation for every class.
- Reliability diagrams before and after temperature scaling.
- Training/ROC/PR/confusion-matrix/size-latency chart generation.
- Streamlit Cloud entry point and cache behavior with a real model.
- Private GitHub token and Kaggle credential handling in Colab.

## Last validation

- Python source files pass `compileall`.
- The Colab notebook and model-config JSON pass JSON parsing.
- Script arguments used by the notebook were checked against `argparse`.
- `__pycache__/` and `*.py[cod]` are ignored by Git.
- Placeholder report generation completes with no fabricated metrics.
- Synthetic validation requiring NumPy/pandas dependencies could not run because ML dependencies are intentionally not installed.
- No fabricated metrics or results are stored.

## Honest placeholders

No results, metrics, figures, or model success claims are present. Reports and app state explicitly indicate that training has not run.

## Phase 1 review and implementation

### Files changed

- `src/data/splits.py`: metadata validation, deterministic lesion-level splitting, split manifests, reuse, fingerprinting, and saved-split verification.
- `src/data/dataset.py`: precomputed paths and labels, cache dimension checks, PIL context managers, and clear missing/corrupt-image errors.
- `scripts/prepare_data.py`: source/cache verification, `--regenerate-splits`, split reuse, partial-cache warnings, and complete-cache checks.
- `scripts/run_eda.py`: training-split-only EDA for class, sample, age, sex, and localization summaries.
- `scripts/run_all_models.py`: verification of saved splits and cache configuration before training starts.
- `src/utils/paths.py`: shared repository-relative path resolution.
- `configs/default.yaml`, `src/utils/paths.py`: existing split and cache configuration remains authoritative.
- `tests/test_phase1.py`: synthetic Phase 1 regression coverage.
- Phase 1 test discovery currently reports 26 tests: 9 passed, 17 skipped, 0 failed.
- Skipped reasons: 15 split/cache tests require pandas, scikit-learn, or Pillow; 2 Pillow cache tests require Pillow.

### Completed requirements

- Metadata is validated for required/empty/duplicate/conflicting values and the exact configured seven classes.
- Lesions are sorted deterministically before stratified splitting; identical metadata and seed produce identical memberships regardless of source row order.
- Generated split files and `split_manifest.json` are saved deterministically, including SHA-256 metadata and file fingerprints.
- Existing complete split sets are reused without overwriting; partial sets and missing manifests raise explicit errors.
- `--regenerate-splits` is opt-in and never runs automatically.
- Reuse and training verify disjoint lesion sets, unique and non-overlapping image IDs, exact-one coverage, original lesion/diagnosis mappings, non-empty splits, all seven classes, manifest configuration, and saved fingerprints.
- EDA reads only `data/splits/train.csv` and uses cached or source training images.
- Cache handling verifies source directories, metadata coverage, dimensions, corruption, reuse, and partial caches.
- Dataset paths and integer labels are precomputed and images are opened with PIL context managers.

### Remaining real-dataset verification

- HAM10000 metadata and source directories have not been downloaded or tested here.
- Real split proportions and class representation must be verified after preparation.
- Real cached-image dimensions and source coverage remain untested.
- Real-dataset EDA figures remain pending.

### Future phases

- Training, model comparison, evaluation, and reporting remain future work.
- Streamlit model integration and real artifact generation remain future work.
- No dataset, pretrained model, checkpoint, credential, or fabricated metric is included.

## Phase 1.1 review and implementation

### Implemented corrections

- Split reuse now treats the three CSV files and `split_manifest.json` as one set. Manifest-only, partial, and all-CSV-without-manifest states are rejected unless `--regenerate-splits` is explicit.
- Cache verification now fully decodes Pillow images with `Image.load()`, detects truncated/invalid JPEG data, wrong dimensions and incompatible modes, and repairs corrupt caches from valid sources.
- Cache identity tracking uses `cache_manifest.json`, source SHA-256 fingerprints, cache SHA-256 fingerprints, resolution, interpolation, cache format and preprocessing policy. Partial runs never set the cache complete.
- Shared path resolution now preserves nested relative paths and consistently applies `--root`, `--config` and `--data-root`. A `data/` prefix is replaced by `--data-root`; absolute paths remain absolute.
- Metadata class validation now requires exactly seven unique entries matching the seven configured HAM10000 classes while preserving configured ordering.
- Split fractions reject NaN, infinity and non-numeric values.
- Test CSV handles are opened with context managers, and Phase 1.1 adds stronger orphan-manifest, cache, path and EDA coverage.
- EDA now raises clear errors for missing metadata or training preparation and only analyzes `train.csv` statistics.

### Tests executed locally

- 54 tests discovered: 20 passed, 34 skipped, 0 failed.
- The original 26 Phase 1 tests are preserved; dependency-dependent cases were skipped locally.
- Skips require pandas/scikit-learn, Pillow or matplotlib in the local environment.
- `python -m compileall -q src scripts app tests`
- `python -m unittest discover -s tests -v`
- `python -W always::ResourceWarning -m unittest discover -s tests -v`
- CLI `--help` checks and `git diff --check`

Dependency availability determines the local skip count. Local dependencies are not installed or changed.

### Pending independent verification

- Full synthetic cache and split suite in an environment with pandas, scikit-learn, Pillow and Matplotlib.
- Cache source-change, resolution-change and preprocessing-policy behavior.
- Truncated JPEG and random-byte repair behavior.
- Resource-warning check across the complete suite.

### Pending real HAM10000 verification

- Real metadata validation and split proportions.
- Real source-image discovery and cache completeness.
- Real training-split EDA.
- No real dataset, pretrained weights or training results are included.

## Phase 1 final corrections

- Corrected the JPEG source-change regression test to use tolerant RGB pixel ranges and `getpixel((0, 0))`; it also checks source/cache fingerprints and cache completeness.
- `verify_cache()` now requires a valid manifest entry for every metadata image, validates SHA-256 fields and dimensions, and rejects malformed, missing, mismatched and obsolete entries. Incomplete checks return diagnostics; strict checks raise.
- `cache_images()` prunes obsolete manifest entries, preserves relevant valid cache entries, and regenerates missing or invalid entries.
- Cache manifest writes are atomic via a same-directory temporary file and `os.replace()`. Preparation is marked incomplete before processing, writes progress every 100 regenerated images, and always writes the final state. A partial run stays incomplete.
- Added cache manifest, obsolete metadata, periodic-write, interruption-recovery and JPEG regression tests.
- Current local validation: 69 tests discovered, 20 passed, 49 skipped, 0 failed. Skips are due to unavailable Pillow, pandas, scikit-learn and matplotlib dependencies. No ResourceWarnings appeared in the warning-enabled run.
- Pending: independent full-dependency test run and real HAM10000 verification. No dataset or model training was run.
