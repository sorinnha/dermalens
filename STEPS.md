# Steps: from zero to the deployed app

You need a Google account, a GitHub account and this repository. You do **not** need a powerful computer:
the training runs on a free GPU in Google Colab.

## Part A: train in Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com), choose **File > Open notebook >
   GitHub**, enter `sorinnha/dermalens` and open `notebooks/train_colab.ipynb`. For a private repository,
   tick **Include private repos**. You can also download the notebook and use the **Upload** tab.
2. **Runtime > Change runtime type > T4 GPU > Save.**
3. If the repository is private, click the key icon on the left and add a secret named `GITHUB_TOKEN`
   (GitHub > Settings > Developer settings > Fine-grained tokens, with read access to *Contents* of this
   repository). Switch on **Notebook access**.
4. Run the cells from top to bottom.
   - The dataset download normally needs no Kaggle account. If it fails, the cell prints what to do.
   - The **smoke test** checks everything in a few minutes. Only continue if it ends without an error.
   - The **full training** takes a few hours. Keep the tab open.
5. **If Colab disconnects**, reconnect and run all cells from the top again. Checkpoints are saved in your
   Google Drive (`DermaLens/checkpoints`). Finished models are skipped, and an unfinished one loses at most
   5 epochs.
6. The last cell downloads `dermalens_outputs.zip`.

## Part B: check the results

Unzip `dermalens_outputs.zip` into your copy of the repository and replace the existing files. Then:

1. Read `reports/evaluation_report.md`. It says which targets were met.
2. If a target was missed, run the optional cell **Improvement rounds** in Colab and download the zip again.
   If it is still missed, report it honestly. That is what the project rules ask for.
3. Look at `reports/figures/gradcam/correct.png` and `incorrect.png` and write 3 to 5 sentences in
   `reports/gradcam_notes.md`: does the model look at the lesion, or at hair, rulers and corners?
   Then run `python scripts/make_report.py` so your notes appear in the report.
4. `reports/results_for_slides.md` has the table and the key points for the presentation.

**Do not change settings after looking at the test results.** Decisions may only use validation results.

## Part C: run the app on your computer

Install Python 3.12, open a terminal in the project folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # macOS and Linux
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens in the browser at `http://localhost:8501`. Without a trained model it says "Model not trained
yet".

## Part D: put the app online

1. Push the results to GitHub:

   ```bash
   git add models results reports data/splits app/samples README.md
   git commit -m "Add trained model and results"
   git push
   ```

2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Repository: this one. Branch: `main`. Main file path: `app/streamlit_app.py`.
4. **Advanced settings > Python version: 3.12**, then **Deploy**. The first start takes several minutes.

## Training on your own computer instead

This only makes sense with an NVIDIA GPU. On a CPU the script cuts the training to 8 epochs, and it still
takes many hours.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows, or: source .venv/bin/activate
# Windows with an NVIDIA GPU: run this line first
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt

python scripts/prepare_data.py
python scripts/run_all_models.py --smoke-test
python scripts/run_all_models.py
```

To download the dataset by hand, get it from
[Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and unzip it like this:

```text
data/raw/HAM10000_metadata.csv
data/raw/HAM10000_images_part_1/ISIC_....jpg
data/raw/HAM10000_images_part_2/ISIC_....jpg
```

## If something goes wrong

| Problem | Solution |
|---|---|
| `CUDA out of memory` | Add `--batch-size 16 --restart`. All models must then be trained with 16. |
| "trained with different settings" | A setting was changed between runs. Undo it, or train again with `--restart`. |
| Evaluate Colab checkpoints on a computer without a GPU | `python scripts/run_all_models.py --skip-training` |
| Error in a DataLoader worker (Windows) | Add `--workers 0`. |
| ImageNet weights cannot be downloaded | Check the internet connection and run the same command again. |
| Colab says "GPU not available" | The free quota is used up. Wait some hours, then continue. Nothing is lost. |
| Test the app with the smoke test model | `streamlit run app/streamlit_app.py -- --root smoke` |
| Streamlit Cloud: error while installing | Check that Python 3.12 is selected under Advanced settings. |

All settings are in `configs/default.yaml`. For a quick change use `--set`, for example
`python scripts/run_all_models.py --set training.imbalance=focal --restart`.
