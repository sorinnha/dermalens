# DermaLens

**Skin Cancer Classification using Deep Learning**

> Explainable skin lesion classification with deep learning.

DermaLens sorts dermoscopic images into seven types of skin lesion. It compares a custom CNN with four
transfer learning models under identical conditions, shows which image areas led to each prediction
(Grad-CAM), and runs the best model in a web app.

> **Not a medical device.** This is an academic screening-support demo. It must not be used to
> diagnose, or to rule out, any disease. Always ask a dermatologist.

**Live app:** not online yet. Follow the guide below, then put your link here.

## Results

<!-- RESULTS:START -->
Not trained yet. This table is filled in automatically by `python scripts/run_all_models.py`.
<!-- RESULTS:END -->

# Full guide: from zero to the live app

Everything happens in the browser. You do not need to install anything or own a powerful computer.

| Step | What you do | Where | Your time |
|---|---|---|---|
| 1 | Get your own copy of the project | GitHub | 5 minutes |
| 2 | Train the models | Google Colab, free GPU | 15 minutes, then it runs for a few hours |
| 3 | Check the results and upload them | Google Colab | 30 minutes |
| 4 | Put the app online | Streamlit Community Cloud, free | 10 minutes |
| 5 | Show it live | any browser, also on a phone | |

You need a Google account and a GitHub account.

## Step 1: Get your own copy

Streamlit only puts apps online from a repository that **you own** (it needs admin rights).

- **You own `sorinnha/dermalens`:** nothing to do, go to step 2.
- **Someone else owns it:** sign in to GitHub, open this page and click **Fork** at the top right, then
  **Create fork**. You now have `your-name/dermalens`. Use that name everywhere below.

## Step 2: Train the models

1. Open the training notebook:
   **[Open in Google Colab](https://colab.research.google.com/github/sorinnha/dermalens/blob/main/notebooks/train_colab.ipynb)**
2. Choose **Runtime > Change runtime type > T4 GPU > Save**.
3. **Only if you made a fork:** in the third code cell change `REPO = "sorinnha/dermalens"` to
   `REPO = "your-name/dermalens"`.
4. Run the cells one after the other with the play button on the left of each cell. Allow access to Google
   Drive when Colab asks. Your progress is saved there.
   - **Data** downloads the HAM10000 dataset (about 3 GB). No Kaggle account is normally needed. If the
     download fails, the cell prints what to do.
   - **Smoke test** checks the whole project in a few minutes. Its numbers mean nothing. Only continue if it
     ends without an error.
   - **Full training** trains and tests all five models. This takes a few hours. Keep the tab open and the
     computer awake.
5. **If Colab disconnects, nothing is lost.** Connect again and run all cells from the top. Finished models
   are skipped, and an unfinished one loses at most 5 epochs.

## Step 3: Check the results and upload them

Stay in the same notebook.

1. **Read the report** in part 5. It shows every metric and says which targets were met:

   | Target | Value |
   |---|---|
   | Accuracy | at least 0.85 |
   | Macro-F1 | at least 0.75 |
   | Macro ROC-AUC | at least 0.95 |
   | Melanoma recall | at least 0.75 |

2. **Write your Grad-CAM notes** in the cell below the report: 3 to 5 sentences about what the model looks at.
3. **If a target was missed**, set `RUN_IMPROVEMENT = True` in part 6 and run the cell. It tries up to three
   improvements. If the target is still missed, report it honestly. **Do not change settings because of the
   test results**, only validation results may be used for decisions.
4. **Save a copy** with part 7. You get `dermalens_outputs.zip`, also in your Google Drive.
5. **Upload to GitHub** with part 8. It needs a GitHub token once:
   - Open [github.com/settings/personal-access-tokens/new](https://github.com/settings/personal-access-tokens/new).
     **Repository access:** *Only select repositories*, then pick your `dermalens`. **Permissions:** add
     *Contents* with *Read and write*. Generate the token and copy it.
   - In Colab click the key icon on the left and add a secret with the name `GITHUB_TOKEN` and the token as
     value. Switch on **Notebook access**.
   - Run the cell. It ends with "Uploaded".
6. **Check:** the folder `models/` on GitHub now contains `best_model.pt` and `model_config.json`, and the
   results table at the top of this page is filled in.

<details>
<summary>Upload without a token, from your computer</summary>

The upload page on the GitHub website only accepts files up to 25 MB, and some models are larger. Use git
or [GitHub Desktop](https://desktop.github.com) instead. Clone your repository, unzip
`dermalens_outputs.zip` into it, replace the existing files and run:

```bash
git add models results reports data/splits app/samples README.md
git commit -m "Add trained model and results"
git push
```

</details>

## Step 4: Put the app online

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with the GitHub account that owns the
   repository. Allow the access Streamlit asks for.
2. Click **Create app** at the top right and choose to deploy from GitHub.
3. Fill in the form:

   | Field | Value |
   |---|---|
   | Repository | `your-name/dermalens` (or `sorinnha/dermalens` if you own it) |
   | Branch | `main` |
   | Main file path | `app/streamlit_app.py` |
   | App URL | a free name of your choice, for example `dermalens-demo` |

4. Open **Advanced settings**, choose **Python 3.12** and save.
5. Click **Deploy**. The first start takes several minutes because PyTorch is installed.
6. Your app now has a public address like `https://dermalens-demo.streamlit.app`. Open it in a private browser
   window to check that other people can see it without signing in. If they cannot, open the app's settings
   on share.streamlit.io and make it public under **Sharing**.
7. Edit `README.md` on GitHub and put the address next to **Live app** at the top.

The app updates itself when something changes on GitHub, so after a new training you only repeat the upload.
If you put the app online before training, it works but says "Model not trained yet".

## Step 5: Show it live

**Before the presentation**

- Open the link about 15 minutes earlier. Free apps go to sleep after 12 hours without visitors. If you see a
  sleep page, click the button to wake the app up, then wait until it has loaded.
- Predict one sample image, so that the model is already loaded.
- Have a backup without internet: [run the app on your laptop](#run-the-app-on-your-computer), or take a few
  screenshots.

**A demo in about 3 minutes**

1. **Predict** tab: choose **Use a sample image** and pick *Melanoma*. Show the predicted class, the
   calibrated confidence and the advice to see a dermatologist. The app also shows the true class of the
   sample.
2. **What the model looked at:** explain the Grad-CAM heatmap. Red areas influenced the prediction most. Move
   the slider **Heatmap strength**.
3. **Probability of each class:** show which other classes the model considered.
4. Pick a second sample, or upload a dermoscopic image. If a prediction is wrong, say so and use it to
   explain the limitations.
5. **Model performance** tab: compare the five models, then show the project targets, the results per class
   and the confusion matrix.
6. **About** tab: finish with the dataset, the method and the disclaimer.

Everybody in the room can open the link on a phone. The table and the key points for your slides are in
`reports/results_for_slides.md`, all details are in `reports/evaluation_report.md`.

## Finished?

- [ ] The results table at the top of this page shows real numbers
- [ ] `models/best_model.pt` is on GitHub
- [ ] `reports/evaluation_report.md` contains your Grad-CAM notes
- [ ] The live link opens in a private browser window and predicts a sample image
- [ ] The live link is at the top of this README

## If something goes wrong

| Problem | Solution |
|---|---|
| Colab: "No GPU" or "GPU not available" | Choose the T4 GPU (step 2). If the free quota is used up, wait some hours and continue. Nothing is lost. |
| `CUDA out of memory` | Add `--batch-size 16 --restart` to the training command. All models must then be trained with 16, and `improve.py` needs `--batch-size 16` too. |
| "trained with different settings" | A setting was changed between runs. Undo it, or train again with `--restart`. |
| ImageNet weights cannot be downloaded | Run the same cell again. |
| Upload cell: "GitHub refused the upload" | The token needs *Contents: Read and write* for this repository, and `REPO` must be your repository. |
| Streamlit does not list the repository, or says you need admin rights | You do not own it. Make a fork (step 1). |
| Streamlit: error while installing | Python must be 3.12. To change it, delete the app and deploy it again. |
| App says "Model not trained yet" | `models/best_model.pt` or `models/model_config.json` is missing on GitHub. Repeat the upload in step 3. |
| App is slow or shows an old version | Open the app on share.streamlit.io and choose **Reboot**. |
| Error in a DataLoader worker (Windows) | Add `--workers 0`. |

# Working on your own computer

## Run the app on your computer

Install Python 3.12, download your repository, open a terminal in its folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # macOS and Linux
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`. After the installation it works without internet.

## Train on your computer instead of Colab

This only makes sense with an NVIDIA GPU. On a CPU the script cuts the training to 8 epochs, and it still
takes many hours. Use `git clone`, not the ZIP download, otherwise you cannot upload the results later.

```bash
git clone https://github.com/sorinnha/dermalens.git        # your own fork: your-name/dermalens
cd dermalens
python -m venv .venv-train
.venv-train\Scripts\activate       # Windows, or: source .venv-train/bin/activate
# Windows with an NVIDIA GPU: run this line first
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt

python scripts/prepare_data.py                     # download, split, cache, EDA plots
python scripts/run_all_models.py --smoke-test      # quick check
python scripts/run_all_models.py                   # train, evaluate, export, write reports
python scripts/improve.py                          # optional, if a target is missed
python scripts/make_report.py                      # after writing reports/gradcam_notes.md
```

**GPU with 4 GB of memory:** add `--batch-size 16` to every `run_all_models.py` and `improve.py` command,
including the smoke test. As a guide, the five models took about 8 hours on a GTX 1650 and the improvement
rounds another 5.5 hours.

If training stops, run the same command again. It continues where it stopped. Afterwards upload the results:

```bash
git add models results reports data/splits app/samples README.md
git commit -m "Add trained model and results"
git push
```

All settings are in `configs/default.yaml`. For a quick change use `--set`, for example
`python scripts/run_all_models.py --set training.imbalance=focal --restart`.

Other useful commands:

```bash
python scripts/run_all_models.py --skip-training          # evaluate finished checkpoints, also without a GPU
streamlit run app/streamlit_app.py -- --root smoke        # try the app with the smoke test model
```

To download the dataset by hand, get it from
[Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and unzip it like this:

```text
data/raw/HAM10000_metadata.csv
data/raw/HAM10000_images_part_1/ISIC_....jpg
data/raw/HAM10000_images_part_2/ISIC_....jpg
```

# About the project

## What it covers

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

The app installs `requirements.txt` with the small CPU version of PyTorch. It does not use OpenCV, so the
usual `libGL.so.1` error on Streamlit Cloud cannot happen.

### Correction after the first training run

The first full training run had an error in the loss function. The class weights are meant to make images of
rare classes count more. By mistake they also acted on the label smoothing, so an image of a mole (nv) was
trained towards only 47% nv, but 21% df and 17% vasc. The error was found while reviewing the results of that
run. It is corrected in `src/train.py` (`SmoothedCrossEntropy`), and `tests/test_core.py` checks it. Models
trained before the correction must be trained again.

For transparency, these are the test results of the first run:

| Model | Accuracy | Macro-F1 | ROC-AUC | Melanoma recall |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 0.815 | 0.676 | 0.920 | 0.711 |
| DenseNet121 | 0.811 | 0.668 | 0.872 | 0.711 |
| MobileNetV2 | 0.778 | 0.631 | 0.923 | 0.705 |
| ResNet50 | 0.757 | 0.611 | 0.920 | 0.759 |
| Custom CNN | 0.537 | 0.369 | 0.787 | 0.729 |
| DenseNet121 (tuned) | 0.813 | 0.673 | 0.930 | 0.705 |
| Ensemble of top 2 | 0.822 | 0.709 | 0.934 | 0.735 |

## Folders

```text
configs/     default.yaml (all settings), improvement.yaml (improvement rounds)
data/        raw/ and cache/ (not in git), splits/ (saved train, val and test lists)
src/         data, models, train, evaluate, calibration, gradcam, infer, plots, report, pipeline
scripts/     prepare_data.py, run_all_models.py, improve.py, make_report.py
notebooks/   train_colab.ipynb
models/      exported model for the app
results/     metrics (CSV and JSON)
reports/     evaluation_report.md, results_for_slides.md and figures/
app/         streamlit_app.py and samples/
tests/       checks for splits, metrics, calibration, Grad-CAM and preprocessing
```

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
