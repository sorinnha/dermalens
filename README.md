# DermaLens

**Skin Cancer Classification using Deep Learning**

> Explainable skin lesion classification with deep learning.

DermaLens sorts dermoscopic images into seven types of skin lesion. It compares a custom CNN with four
transfer learning models under identical conditions, shows which image areas led to each prediction
(Grad-CAM), and runs the best model in a web app.

> **Not a medical device.** This is an academic screening-support demo. It must not be used to
> diagnose, or to rule out, any disease. Always ask a dermatologist.

**New here? Follow [STEPS.md](STEPS.md).** It goes from zero to the deployed app.

## Results

<!-- RESULTS:START -->
Not trained yet. This table is filled in automatically by `python scripts/run_all_models.py`.
<!-- RESULTS:END -->

## What the project covers

| Requirement | Where |
|---|---|
| Multi-class classification, 7 classes | whole pipeline |
| No data leakage: split by `lesion_id`, 70/15/15, checked at every start | `src/data.py` |
| Class imbalance: weighted loss, focal loss or balanced sampler | `src/train.py` |
| Fair comparison: one config for all models, enforced with a fingerprint | `configs/default.yaml`, `src/pipeline.py` |
| Custom CNN, ResNet50, EfficientNet-B0, DenseNet121, MobileNetV2 | `src/models.py` |
| Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, 95% intervals | `src/evaluate.py` |
| Size, parameters and CPU time per image | `src/evaluate.py` |
| Calibrated confidence (temperature scaling, ECE) | `src/calibration.py` |
| Grad-CAM explanations | `src/gradcam.py` |
| Up to 3 improvement rounds, test-time augmentation, ensemble | `scripts/improve.py` |
| Web app | `app/streamlit_app.py` |

## Quick start

Training needs a GPU to be practical. The easiest way is the free GPU in Google Colab:
[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).

On your own computer:

```bash
python -m venv .venv
source .venv/bin/activate                          # Windows: .venv\Scripts\activate
pip install -r requirements-train.txt

python scripts/prepare_data.py                     # download, split, cache, EDA plots
python scripts/run_all_models.py --smoke-test      # quick check
python scripts/run_all_models.py                   # train, evaluate, export, write reports
python scripts/improve.py                          # optional, if a target is missed

streamlit run app/streamlit_app.py
```

If training stops, run the same command again. It continues where it stopped.

## How it works

1. **Split.** HAM10000 has several photos of some lesions. Whole lesions are assigned to train,
   validation or test, so no lesion is in two splits.
2. **Training.** All models use the same split, seed, image size, augmentation, optimizer, schedule,
   loss and epoch budget. Pretrained models train the new head first, then all layers.
3. **Selection.** The best model is chosen by validation macro-F1 (70%) and melanoma recall (30%). If models are
   within 0.01 of each other, the smaller and faster one wins.
4. **Test.** The test set is used only for the final numbers.
5. **Export.** `models/best_model.pt` and `models/model_config.json` are everything the app needs.
   Weights above 50 MB are stored as 16-bit floats to stay below GitHub's 100 MB limit.

Outputs: `results/` (CSV and JSON), `reports/evaluation_report.md`, `reports/results_for_slides.md` and
`reports/figures/`.

## Folders

```text
configs/     default.yaml (all settings), improvement.yaml (improvement rounds)
data/        raw/ and cache/ (not in git), splits/ (saved train, val and test lists)
src/         data, models, train, evaluate, calibration, gradcam, infer, plots, report, pipeline
scripts/     prepare_data.py, run_all_models.py, improve.py, make_report.py
notebooks/   train_colab.ipynb
models/      exported model for the app
results/     metrics
reports/     reports and figures
app/         streamlit_app.py and samples/
tests/       checks for splits, metrics, calibration, Grad-CAM and preprocessing
```

## Deployment on Streamlit Community Cloud

1. Train the models and push `models/`, `results/`, `reports/`, `data/splits/` and `app/samples/`.
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Choose this repository and the branch `main`. Main file path: `app/streamlit_app.py`.
4. Under **Advanced settings** choose Python 3.12, then click **Deploy**.

The app uses `requirements.txt`, which installs the small CPU version of PyTorch. OpenCV is not used at
all, so the usual `libGL.so.1` error on Streamlit Cloud cannot happen.

## Limitations

- HAM10000 is very imbalanced: about 67% moles, about 1% each for df and vasc.
- The images come from Austria and Australia, mostly from light-skinned patients.
- There is one dataset only, without external or clinical validation.
- The model always answers with one of seven classes. It cannot detect photos that do not show a skin
  lesion or were not taken with a dermatoscope.

## Dataset

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
[doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

Licence: CC BY-NC 4.0, non-commercial use only. The dataset is not part of this repository. Seven sample
images from it are used in the app.

## Team

Aaryan Pawar, Mohd Kaif, Rohit Soni, Swapnil Maske. Guide: Prof. Digambar Jadhav.
B.E. Computer Engineering, Dr. D. Y. Patil Institute of Technology, Pimpri, Pune. A.Y. 2026-27.
