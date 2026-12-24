# DermaLens Evaluation Report

**Status:** Not trained yet. No results, metrics, or figures are available.

## Study design

- Split: 70% train, 15% validation, 15% test by disjoint `lesion_id`
- Seed: 42
- Validation is used for early stopping, thresholding, temperature scaling, and model selection.
- Test data is reserved for final reporting only.

## Targets

The following are goals, not observed results:

- Accuracy: 0.85
- Macro-F1: 0.75
- Macro ROC-AUC: 0.95
- Melanoma recall: 0.75

## Results

Test metrics, confidence intervals, plots, and weak-class analysis are pending completed training.

## Limitations

- HAM10000 class imbalance and sampling bias
- Rare-class underrepresentation
- Domain shift outside dermoscopic clinical imaging
- Confidence is not diagnosis
- Academic screening support only, not a medical device
