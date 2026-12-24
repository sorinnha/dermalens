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
