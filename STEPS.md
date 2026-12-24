# Beginner Steps: Train and Deploy DermaLens

## 1. Open the notebook

1. Upload `notebooks/train_colab.ipynb` to Google Colab.
2. Change the runtime to **T4 GPU** under Runtime > Change runtime type.
3. In Colab Settings > Secrets, add:
   - `GITHUB_TOKEN` if the repository is private
   - `KAGGLE_USERNAME`
   - `KAGGLE_KEY`

## 2. Run setup

Run each notebook cell in order. The notebook:

- mounts Google Drive
- clones the repository
- sets Kaggle credentials
- downloads HAM10000
- creates the 256 px cache
- creates and verifies disjoint lesion-ID splits

Do not upload a Kaggle JSON file or token to GitHub.

## 3. Smoke test

Run the smoke-test cell. It trains for 1 epoch with only 5% of the training split. It checks that the environment and code work before longer training.

## 4. Train models

Run the full-training section once the smoke test passes. Train:

- custom_cnn
- resnet50
- efficientnet_b0
- densenet121
- mobilenetv2_100

The notebook saves checkpoints to Google Drive regularly and supports resume after disconnects. Only validation data is used for model selection and early stopping.

## 5. Review validation results

Check validation macro-F1 and melanoma recall in `results/experiment_log.csv`. Do not tune by looking at test metrics. If a target is missed, log at most three validation-selected improvement rounds.

## 6. Copy artifacts back

From Google Drive, copy these files to the repository:

- `models/best_model.pt`
- `models/model_config.json`
- `results/all_models_test_metrics.csv`
- `results/per_class_metrics_<model>.csv`
- `reports/evaluation_report.md`
- `reports/results_for_slides.md`
- `app/samples/` test images

Do not copy the raw HAM10000 dataset or Kaggle credentials.

## 7. Train on your own PC

Use Python 3.10 or 3.11. From the repository root:

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-train.txt
```

If a GPU is available, install the CUDA build appropriate for your NVIDIA driver instead of changing `run_all_models.py`. The script auto-selects CUDA, Apple MPS, or CPU.

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-train.txt
```

### Put the HAM10000 dataset here

Download HAM10000 yourself from Kaggle, then place the files with these exact names and folders:

```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
│   └── ISIC_*.jpg
└── HAM10000_images_part_2/
    └── ISIC_*.jpg
```

Do not place the images inside `data/images_256/`; the preparation script creates that cache.

Create splits and the 256 px cache:

```bash
python scripts/prepare_data.py --config configs/default.yaml
```

Optional cache limit for a quick data check:

```bash
python scripts/prepare_data.py --config configs/default.yaml --limit 100
```

Run EDA:

```bash
python scripts/run_eda.py --config configs/default.yaml
```

Run a 1-epoch, 5%-data smoke test:

```bash
python scripts/run_all_models.py --config configs/default.yaml --smoke-test
```

Run every model with the default 30-epoch configuration:

```bash
python scripts/run_all_models.py --config configs/default.yaml
```

Useful local overrides:

```bash
python scripts/run_all_models.py --config configs/default.yaml --device cpu --workers 0 --batch-size 16
python scripts/run_all_models.py --config configs/default.yaml --device cuda --models resnet50 efficientnet_b0
python scripts/run_all_models.py --config configs/default.yaml --epochs 5 --smoke-test
python scripts/run_all_models.py --root /absolute/path/to/dermalens --data-root /absolute/path/to/data
```

After training, generate or refresh the Markdown reports:

```bash
python scripts/make_report.py
```

## 8. Run the app locally

Install app-only dependencies:

```bash
python -m venv .venv-app
# Activate it using the Windows or macOS/Linux activation command above.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Open the local URL shown by Streamlit. Before a model exists, the app displays **Model not trained yet** instead of crashing.

## 9. Deploy on Streamlit Cloud

1. Commit the app and trained model files to GitHub.
2. Create a Streamlit Cloud app.
3. Use `app/streamlit_app.py` as the entry point.
4. Use `requirements.txt`.
5. Confirm the model is under 100 MB.
6. Test upload and sample-image prediction.

## 10. Safety

The app must always show the academic screening-support disclaimer and advise professional review for high-concern classes.
