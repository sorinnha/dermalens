# Build "DermaLens" (code only, no training)

You are a senior ML engineer and Python full-stack developer. Build this project in this repository.

## Rules for this session (highest priority)
- Write all code for Phase 1 and Phase 2 without stopping for approval.
- Do NOT train, download the dataset or pretrained models, or install ML libraries here. Syntax checks are fine.
- Never invent results, metrics or figures. Leave clearly marked placeholders.
- Keep PROGRESS.md updated (done / left / untested) so another session or tool can continue.
- Write STEPS.md for a beginner: Colab training, copying results back, Streamlit deployment.

## Project
- Final-year B.E. Computer Engineering, Dr. D. Y. Patil Institute of Technology, Pimpri, Pune, A.Y. 2026-27.
- Team: Aaryan Pawar, Mohd Kaif, Rohit Soni, Swapnil Maske. Guide: Prof. Digambar Jadhav.
- Title: "Skin Cancer Classification using Deep Learning". Name: DermaLens.
- Tagline: "Explainable skin lesion classification with deep learning."
- Problem: classify 7 lesion types in HAM10000 (10,015 dermoscopic images: akiec, bcc, bkl, df, mel, nv, vasc), comparing a custom CNN with transfer learning. nv is about 67%; df and vasc about 1% each.
- Approved objectives: preprocess HAM10000; baseline custom CNN; ResNet50, EfficientNet, DenseNet121, MobileNetV2; compare by accuracy, precision, recall, F1, ROC-AUC, confusion matrix; Streamlit app; Grad-CAM; inference time and model size.
- The work must show: multi-class classification, imbalance handling, fair comparison, explainability, per-class evaluation, confidence scores and a friendly interface.

## Non-negotiable rules
1. No leakage: stratified group split by lesion_id, 70/15/15, fixed seed. Verify and print that lesion_id sets are disjoint. Save split CSVs and reuse them.
2. Test set is for final reporting only. All tuning, early stopping, model selection, thresholds and temperature use validation.
3. Fair comparison: same splits, seed, 224x224, augmentation, optimizer, scheduler, epoch budget, early stopping and loss. Only architecture differs.
4. Honest reporting, including weak classes and missed targets.
5. Augmentation and class weights on training data only. Never oversample before splitting.
6. Set seeds, save configs and per-experiment results.
7. Academic screening-support demo, NOT a medical device. Disclaimer in app, README and report.

## Data and training (run in Colab)
- notebooks/train_colab.ipynb gets this repo (handle private repos with a token from Colab secrets), downloads kmader/skin-cancer-mnist-ham10000 with Kaggle credentials, caches images resized to 256x256, saves checkpoints and results to Google Drive, and resumes after disconnects. Include a 1-epoch, 5% smoke test.
- Config-driven (configs/default.yaml). EDA: class distribution, sample grid, age/sex/localization summaries.
- Train augmentation: flips, rotation, RandomResizedCrop 0.7-1.0, mild color jitter. Val/test: resize and ImageNet normalization.
- Class-weighted cross-entropy by default; optional focal loss and WeightedRandomSampler.
- AdamW, warmup + cosine, label smoothing 0.05-0.1, mixed precision, early stopping on val macro-F1 (patience 8).
- Models: custom_cnn (from scratch, 4-5 blocks, 1-4M params), resnet50, efficientnet_b0, densenet121, mobilenetv2_100 (timm). Pretrained ones: about 3 epochs head only, then unfreeze with backbone LR 10x lower.

## Evaluation
- Per model on test: accuracy, balanced accuracy, macro/weighted and per-class precision/recall/F1, ROC-AUC, PR-AUC, confusion matrices, melanoma sensitivity, 95% bootstrap CIs (1000) for accuracy and macro-F1.
- Efficiency: parameters, size in MB, CPU inference time (batch 1, 100 runs after warmup), training time.
- Best model: chosen on val macro-F1 and melanoma recall, then size and latency. Reliability diagram, ECE before and after temperature scaling fitted on val, Grad-CAM grid (correct and wrong per class).
- Outputs: results/all_models_test_metrics.csv, results/per_class_metrics_<model>.csv, comparison charts, ROC and training curves, size/latency plot, reports/evaluation_report.md (with limitations), reports/results_for_slides.md.
- Targets (goals only): accuracy 0.85, macro-F1 0.75, macro AUC 0.95, melanoma recall 0.75. If missed, support up to 3 rounds decided on validation (LR/epochs, augmentation, loss, resolution for all models, TTA, ensemble), logged in results/experiment_log.csv.

## Streamlit app
- Predict: upload or sample image, input checks, class name, calibrated confidence, Plotly chart of 7 probabilities, Grad-CAM beside original, inference time. Risk tiers: mel and bcc malignant; akiec pre-malignant; rest benign. Advise a dermatologist for the first two tiers. Warn when confidence < 0.60 or entropy is high, and that non-dermoscopic images cannot be detected.
- Model Performance: tables and figures from results.
- About: summary, HAM10000 citation (Tschandl et al., 2018) and license, method, limitations and bias, team, guide, college.
- Medical theme, disclaimer always visible, friendly errors, cached CPU model, one model at a time.
- Before a model exists, show "model not trained yet" instead of crashing.
- Artifacts: models/best_model.pt and models/model_config.json (architecture, class order, image size, temperature, threshold). Inference preprocessing must match training. Shared code in src/.
- The notebook also exports one test image per class to app/samples/.

## Deployment and docs
- requirements-train.txt (full) and requirements.txt (app only, pinned, CPU torch via https://download.pytorch.org/whl/cpu, opencv-python-headless).
- Weights under 100 MB. Never commit the raw dataset or tokens.
- README.md: overview, results placeholder, setup, training, running, Streamlit Cloud steps, limitations, disclaimer.

## Structure
configs/, data/splits/, src/ (data, models, train, evaluate, gradcam, calibration, infer, utils), scripts/ (prepare_data, run_all_models, make_report), notebooks/, models/, results/, reports/, app/, .streamlit/config.toml
