# DermaLens

**Skin Cancer Classification using Deep Learning**

> Explainable skin lesion classification with deep learning.

DermaLens is a final-year B.E. Computer Engineering project for A.Y. 2026-27 at Dr. D. Y. Patil Institute of Technology, Pimpri, Pune.

## Team

- Aaryan Pawar
- Mohd Kaif
- Rohit Soni
- Swapnil Maske
- Guide: Prof. Digambar Jadhav

## Medical disclaimer

DermaLens is academic screening support, **not a medical device**. It does not diagnose disease and must not replace a qualified dermatologist.

## Project status

The Phase 1 and Phase 2 code is implemented. No dataset, pretrained model, or training result is included. The result files and report currently contain placeholders only.

## What it implements

- Stratified lesion-ID group splits: 70% train, 15% validation, 15% test
- Training-only augmentation and class-weighted cross-entropy
- Custom CNN, ResNet50, EfficientNet-B0, DenseNet121, and MobileNetV2
- Validation-based early stopping and model selection
- Per-class precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrices
- Bootstrap confidence intervals, temperature scaling, and Grad-CAM
- CPU latency and model-size measurements
- Streamlit prediction and performance interface

## Dataset

HAM10000 is the 10,015-image dermoscopic dataset used in this project. It contains seven classes:
`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`.

- Citation: Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, 2018.
- License: Dataset usage must follow the original CC BY-NC 4.0 terms and Kaggle hosting terms.

## Setup

Create a virtual environment and install app dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Colab training, use `requirements-train.txt`.

## Prepare data and splits

Place the Kaggle files under `data/` or run the Colab notebook. Then:

```bash
python scripts/prepare_data.py
python scripts/run_all_models.py --smoke-test
python scripts/make_report.py
```

For a local NVIDIA GPU or CPU run, install `requirements-train.txt`, place
`HAM10000_metadata.csv` and both `HAM10000_images_part_*` folders under `data/`,
then use:

```bash
python scripts/prepare_data.py --config configs/default.yaml
python scripts/run_all_models.py --config configs/default.yaml --smoke-test
python scripts/run_all_models.py --config configs/default.yaml
python scripts/run_all_models.py --config configs/default.yaml --device cpu --workers 0
```

`run_all_models.py` auto-selects CUDA, Apple MPS, or CPU unless `--device` is set.

The split script verifies that `lesion_id` sets are disjoint before writing:

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
```

The test split must only be used for final reporting.

## Colab training

Open `notebooks/train_colab.ipynb` in Google Colab.

1. Mount Google Drive.
2. Add the GitHub token and Kaggle credentials as Colab Secrets when needed.
3. Run setup and download cells.
4. Run the 1-epoch smoke test before full training.
5. Run all configured models.
6. Copy checkpoints and `results/`, `reports/`, and sample images back to this repository.

## Run the app

```bash
streamlit run app/streamlit_app.py
```

Before training, the app intentionally displays: **"Model not trained yet."**

## Streamlit Cloud

1. Push this repository to GitHub without raw dataset files or credentials.
2. Add `app/streamlit_app.py` as the main file.
3. Set the requirements file to `requirements.txt`.
4. Upload a trained `models/best_model.pt` and `models/model_config.json` through a secure workflow.
5. Keep the model under 100 MB.

## Repository layout

```text
configs/       Training configuration
data/splits/   Saved lesion-ID group splits
src/           Shared data, model, training, evaluation, and inference code
scripts/       Data preparation and reporting entry points
notebooks/     Colab training notebook
models/        Trained artifact destination
results/       Metrics and experiment logs
reports/       Evaluation reports
app/           Streamlit app and samples
.streamlit/    Streamlit theme/configuration
```

## Limitations

- Training is not included and no results are claimed.
- The dataset is highly imbalanced, especially for `df` and `vasc`.
- Training-domain performance may not generalize to clinical practice.
- Confidence scores support, but do not prove, diagnosis.
- Dermoscopic and non-dermoscopic image domains should not be treated as interchangeable.
