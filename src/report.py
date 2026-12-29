"""Builds the Markdown reports from the files in results/. It only repeats saved
numbers, so nothing in the reports can differ from what was measured."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import FULL_NAMES
from src.models import display_name
from src.utils import ROOT, Outputs, UserError, load_json

DISCLAIMER = ("> **Not a medical device.** DermaLens is an academic screening-support demo. It must "
              "not be used to diagnose, or to rule out, any disease.")
TARGET_NAMES = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "macro_roc_auc": "Macro ROC-AUC",
                "melanoma_recall": "Melanoma recall"}
NOTES_TEMPLATE = """<!-- Write your own observations below this line, then run:
     python scripts/make_report.py
Open reports/figures/gradcam/correct.png and incorrect.png and answer:
  - Do the red areas lie on the lesion, on its border, or on normal skin?
  - Does the model react to hair, ruler marks, gel bubbles or dark corners?
  - Do the incorrect predictions look different from the correct ones?
-->
"""


def md_table(header: list[str], rows: list[list], left: int = 1) -> str:
    """Markdown table, the first `left` columns are text and the rest are numbers."""
    align = ["---"] * left + ["---:"] * (len(header) - left)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [header, align, *rows])


def _percent(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.1%}"


def comparison_table(table: pd.DataFrame, best: str | None = None) -> str:
    rows = []
    for _, r in table.iterrows():
        name = display_name(r["model"])
        rows.append([
            f"**{name}**" if r["model"] == best else name,
            f"{r['accuracy']:.3f} ({r['accuracy_low']:.3f} to {r['accuracy_high']:.3f})",
            f"{r['balanced_accuracy']:.3f}", f"{r['macro_precision']:.3f}",
            f"{r['macro_recall']:.3f}",
            f"{r['macro_f1']:.3f} ({r['macro_f1_low']:.3f} to {r['macro_f1_high']:.3f})",
            f"{r['weighted_f1']:.3f}", f"{r['macro_roc_auc']:.3f}", f"{r['macro_pr_auc']:.3f}",
            f"{r['melanoma_recall']:.3f}"])
    return md_table(["Model", "Accuracy (95% CI)", "Balanced acc.", "Macro precision",
                     "Macro recall", "Macro-F1 (95% CI)", "Weighted F1", "ROC-AUC", "PR-AUC",
                     "Melanoma recall"], rows)


def efficiency_table(table: pd.DataFrame) -> str:
    return md_table(
        ["Model", "Parameters (M)", "Size (MB)", "CPU time per image (ms)", "Training (min)",
         "Epochs run", "Best epoch"],
        [[display_name(r["model"]), f"{r['parameters_m']:.2f}", f"{r['size_mb']:.1f}",
          f"{r['latency_ms']:.1f} +/- {r['latency_ms_std']:.1f}", f"{r['training_minutes']:.1f}",
          r["epochs_run"], r["best_epoch"]] for _, r in table.iterrows()])


def target_table(targets: dict) -> str:
    return md_table(["Metric (test set)", "Target", "Result", "Status"],
                    [[TARGET_NAMES[k], f"{t['target']:.2f}", f"{t['value']:.3f}",
                      "met" if t["met"] else "**not met**"] for k, t in targets.items()])


def _confusions(matrix: pd.DataFrame, count: int = 5) -> list[str]:
    pairs = [(matrix.loc[t, p], t, p) for t in matrix.index for p in matrix.columns if t != p]
    lines = []
    for n, t, p in sorted(pairs, reverse=True)[:count]:
        if n:
            total = matrix.loc[t].sum()
            lines.append(f"- {t} predicted as {p}: {n} of {total} {t} images ({n / total:.0%})")
    return lines


def write_reports(out: Outputs) -> list[Path]:
    needed = [out.results / f for f in ("all_models_test_metrics.csv", "best_model.json",
                                        "run_info.json")]
    if not all(path.exists() for path in needed):
        raise UserError("No results found. Run: python scripts/run_all_models.py")
    table = pd.read_csv(needed[0]).sort_values("macro_f1", ascending=False)
    best, info = load_json(needed[1]), load_json(needed[2])
    notes_path = out.reports / "gradcam_notes.md"
    if not notes_path.exists():
        notes_path.write_text(NOTES_TEMPLATE, encoding="utf-8")
    log_path = out.results / "experiment_log.csv"
    extra_path = out.results / "improvement_test_metrics.csv"
    context = {
        "table": table, "best": best, "info": info,
        "per_class": pd.read_csv(out.results / f"per_class_metrics_{best['key']}.csv"),
        "matrix": pd.read_csv(out.results / f"confusion_matrix_{best['key']}.csv",
                              index_col="true"),
        "notes": notes_path.read_text(encoding="utf-8").split("-->")[-1].strip(),
        "has_mistakes": (out.gradcam / "incorrect.png").exists(),
        "log": pd.read_csv(log_path) if log_path.exists() else None,
        "extra": pd.read_csv(extra_path) if extra_path.exists() else None,
    }
    written = []
    for name, text in (("evaluation_report.md", evaluation_report(**context)),
                       ("results_for_slides.md", slides(**context))):
        path = out.reports / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    if out.root == ROOT and not info["smoke_test"]:
        update_readme(table, best)
        written.append(ROOT / "README.md")
    return written


def update_readme(table: pd.DataFrame, best: dict) -> None:
    path = ROOT / "README.md"
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if start not in text or end not in text:
        return
    block = md_table(["Model", "Accuracy", "Macro-F1", "ROC-AUC", "Melanoma recall", "Size (MB)",
                      "CPU time (ms)"],
                     [[display_name(r["model"]), f"{r['accuracy']:.3f}", f"{r['macro_f1']:.3f}",
                       f"{r['macro_roc_auc']:.3f}", f"{r['melanoma_recall']:.3f}",
                       f"{r['size_mb']:.1f}", f"{r['latency_ms']:.0f}"]
                      for _, r in table.iterrows()])
    block += (f"\n\nDeployed model: **{display_name(best['key'])}** (accuracy "
              f"{best['metrics']['accuracy']:.3f}, macro-F1 {best['metrics']['macro_f1']:.3f}). All "
              "numbers were measured on the held-out test set. Details: [reports/evaluation_report.md](reports/evaluation_report.md).")
    path.write_text(text.split(start)[0] + f"{start}\n{block}\n{end}" + text.split(end)[1],
                    encoding="utf-8")


def _banner(info: dict) -> str:
    if info["smoke_test"]:
        return ("> **SMOKE TEST.** These numbers come from a two-epoch run on 5% of the data. They "
                "only show that the code works. Do not use them.\n\n")
    if not info["pretrained"]:
        return ("> **Trained without ImageNet weights** (`--no-pretrained`), so this is not a "
                "transfer learning result.\n\n")
    return ""


def _loss_note(info: dict) -> str:
    """The first training run had an error in the loss. Say so in every report."""
    if info["config"]["training"]["imbalance"] != "weighted_ce":
        return ""
    if info.get("loss_version", 1) == 1:
        return ("\n**Known problem.** These models were trained with the first version of the loss. By "
                "mistake its class\nweights also acted on the label smoothing, which pushed images of the "
                "common classes towards the rare\nones. See *Correction after the first training run* in "
                "`README.md`.\n")
    return ("\n**Second training run.** In a first run the class weights also acted on the label "
            "smoothing by mistake, which\npushed images of the common classes towards the rare ones. The "
            "error was found while reviewing the\nresults of that run, so its test results were already "
            "known. It was corrected and all models were\ntrained again. The numbers of the first run are "
            "listed in `README.md`.\n")


def evaluation_report(table, best, info, per_class, matrix, notes, has_mistakes, log, extra) -> str:
    cfg, leak = info["config"], info["leakage_check"]
    options, aug, data = cfg["training"], cfg["augmentation"], cfg["data"]
    m, key, classes = best["metrics"], best["key"], cfg["classes"]
    counts = info["class_counts"]
    missed = [t for t in best["targets"].values() if not t["met"]]
    melanoma = matrix.loc["mel"]
    missed_mel = melanoma.drop("mel")
    weak = per_class.sort_values("f1").head(3)
    warning, cam = best["warning"], best["gradcam"]
    imbalance = {
        "weighted_ce": f"class-weighted cross-entropy (weights = inverse training frequency to the "
                       f"power {options['class_weight_power']}), label smoothing "
                       f"{options['label_smoothing']}",
        "focal": f"class-weighted focal loss, gamma {options['focal_gamma']}",
        "sampler": "balanced batches (weighted random sampler)",
    }[options["imbalance"]]

    parts = [f"""# DermaLens: evaluation report

*Skin Cancer Classification using Deep Learning*

{DISCLAIMER}

{_banner(info)}## 1. Summary

Selected model: **{display_name(key)}**. It reached an accuracy of {m['accuracy']:.3f}, a macro-F1 of
{m['macro_f1']:.3f}, a macro ROC-AUC of {m['macro_roc_auc']:.3f} and a melanoma recall of
{m['melanoma_recall']:.3f} on the test set.

{target_table(best['targets'])}

{f"{len(missed)} of {len(best['targets'])} targets were not met. The targets are goals, not guarantees, and the results are reported as measured." if missed else "All targets were met."}

## 2. Data and leakage check

HAM10000 contains several photos of some lesions. If photos of one lesion were in both the training
and the test set, the test result would be too good. The split therefore assigns whole lesions
(`lesion_id`), separately for each class, with seed {cfg['seed']}.
""",
        md_table(["Class", "Name", "Train", "Validation", "Test"],
                 [[dx, FULL_NAMES[dx], *(counts[s][dx] for s in ("train", "val", "test"))]
                  for dx in classes]
                 + [["**Total**", "", *(leak["images"][s] for s in ("train", "val", "test"))]], 2),
        f"""
Programmatic check, repeated at the start of every run:

- Lesions shared by train and validation: **{leak['shared_lesions_train_val']}**
- Lesions shared by train and test: **{leak['shared_lesions_train_test']}**
- Lesions shared by validation and test: **{leak['shared_lesions_val_test']}**

The test set was used only for the final numbers. Early stopping, model selection and temperature
scaling used the validation set. The two warning thresholds of the app were fixed in advance.

## 3. Fair comparison

Every model was trained with the same settings. Only the architecture differs. The code stores a
fingerprint of all settings and of the split with each model, and refuses to compare models whose
fingerprints differ (this run: `{info['fingerprint']}`).

| Setting | Value for all models |
|---|---|
| Image size | {data['image_size']} x {data['image_size']}, resized once to {data['cache_size']} x {data['cache_size']} |
| Augmentation (training only) | flips, rotation up to {aug['rotation_degrees']} degrees, random crop {aug['crop_scale'][0]} to {aug['crop_scale'][1]}, colour jitter |
| Loss | {imbalance} |
| Optimizer | AdamW, weight decay {options['weight_decay']}, batch size {options['batch_size']} |
| Learning rate | {options['lr']} for new layers, {options['lr'] * options['backbone_lr_factor']:g} for pretrained layers |
| Schedule | {options['warmup_epochs']} warmup epochs, then cosine |
| Epoch budget | {options['epochs']}, early stopping after {options['patience']} epochs without a better validation macro-F1 |
| Seed | {cfg['seed']} |

The transfer learning models first train only their new head for {options['head_epochs']} epochs with a
frozen backbone, then all layers. The custom CNN has no pretrained layers, so all its layers count as
new from the first epoch. That is part of the difference between the two approaches being compared.
{_loss_note(info)}
## 4. Comparison on the test set
""",
        comparison_table(table, key),
        f"""
The intervals are 95% bootstrap intervals ({cfg['evaluation']['bootstrap_samples']} resamples). Whole
lesions are resampled because photos of the same lesion are not independent. If the intervals of two
models overlap, this test set cannot clearly separate them.

![Model comparison](figures/model_comparison.png)

![Confusion matrices](figures/confusion_matrices_all.png)

![Training curves](figures/training_curves.png)
"""]

    if log is not None:
        columns = ["val_accuracy", "val_macro_f1", "val_macro_roc_auc", "val_melanoma_recall"]
        parts.append("## 5. Improvement rounds\n\nAll decisions used the validation set. These results "
                     "are separate from the comparison above because their settings differ.\n")
        parts.append(md_table(
            ["Step", "Change", "Kept", "Val accuracy", "Val macro-F1", "Val ROC-AUC",
             "Val melanoma recall"],
            [[r["step"], r["change"], "yes" if r["kept"] else "no",
              *(f"{r[c]:.3f}" for c in columns)] for _, r in log.iterrows()], 3))
        parts.append("\nTest results of the configurations that were kept:\n\n"
                     + comparison_table(extra, key) + "\n" if extra is not None else
                     "\nNo step improved the validation score, so the baseline model was kept.\n")
    else:
        parts.append("## 5. Improvement rounds\n\nNot run. See `scripts/improve.py`.\n")

    parts += [f"""## 6. Selected model: {display_name(key)}

Reason: {best['reason']}. The score is the weighted mean of validation macro-F1 and validation
melanoma recall (weight {cfg['selection']['melanoma_weight']}). Models within
{cfg['selection']['tie_margin']} of the best score count as tied, and the smaller, faster one is chosen.
""",
        md_table(["Class", "Name", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Test images"],
                 [[r["class"], FULL_NAMES[r["class"]],
                   *(f"{r[c]:.3f}" for c in ("precision", "recall", "f1", "roc_auc", "pr_auc")),
                   r["support"]] for _, r in per_class.iterrows()], 2),
        f"""
**Weakest classes by F1:** {", ".join(f"{r['class']} ({r['f1']:.3f}, {r['support']} test images)" for _, r in weak.iterrows())}.
Results for classes with few test images are uncertain: one image more or less changes them visibly.

**Melanoma:** {melanoma['mel']} of {melanoma.sum()} melanoma images were found (recall
{m['melanoma_recall']:.3f}). {missed_mel.sum()} were missed{", most often predicted as " + missed_mel.idxmax() if missed_mel.sum() else ""}.
{matrix['mel'].sum() - melanoma['mel']} images of other classes were wrongly predicted as melanoma.

**Most frequent mistakes:**

{chr(10).join(_confusions(matrix)) or "- none"}

![Confusion matrix](figures/confusion_matrix_best_model.png)

![ROC curves](figures/roc_best_model.png)

## 7. Efficiency
""",
        efficiency_table(table),
        f"""
CPU time: batch size 1, mean of {cfg['evaluation']['latency_runs']} runs after warmup, on
{info['latency_cpu']}. Training device: {", ".join(info['training_device'])}.

![Accuracy against cost](figures/accuracy_vs_cost.png)

## 8. Calibration

The temperature was fitted on the validation set: T = {best['temperature']:.3f}
({"the model was overconfident" if best['temperature'] > 1 else "the model was underconfident"}). It
does not change the predicted class.

| | ECE on the test set |
|---|---:|
| Before temperature scaling | {best['ece_before']:.4f} |
| After temperature scaling | {best['ece_after']:.4f} |

{"Temperature scaling improved the calibration." if best['ece_after'] < best['ece_before'] else "Temperature scaling did not improve the calibration on the test set."}

![Reliability diagram](figures/reliability_best_model.png)

**Low-confidence warning.** The app warns if the confidence is below
{cfg['app']['confidence_threshold']:.0%} or the normalised entropy is above {cfg['app']['entropy_threshold']}.
On the test set this flags {_percent(warning['flagged_share'])} of the images. Accuracy is
{_percent(warning['accuracy_flagged'])} on flagged images and {_percent(warning['accuracy_not_flagged'])} on the others.

## 9. Grad-CAM

The examples are chosen at random from the test set, not by hand.

![Correct predictions](figures/gradcam/correct.png)

{"![Incorrect predictions](figures/gradcam/incorrect.png)" if has_mistakes else "There were no incorrect predictions."}

**Focus score.** HAM10000 lesions are mostly centred. On {cam['images']} test images, on average
{_percent(cam['centre_share'])} of the heatmap lies in the central quarter of the image area (an even heatmap
would give 25%). Correct predictions: {_percent(cam['centre_share_correct'])}, incorrect:
{_percent(cam['centre_share_incorrect'])}. This is only a rough indicator, because it does not use the real
lesion outline.

**Observations.** {notes or "*Not written yet. Look at the two figures, write your observations in `reports/gradcam_notes.md` and run `python scripts/make_report.py`.*"}

## 10. Limitations

- **Class imbalance.** nv makes up about 67% of the data, df and vasc about 1% each. Class weights
  reduce the effect but cannot replace missing examples.
- **Demographic bias.** The images come from Austria and Australia, mostly from light-skinned
  patients. The results may not hold for darker skin.
- **One dataset.** All splits come from HAM10000. There was no external validation, so performance on
  other cameras and clinics is unknown.
- **Diagnosis labels.** Only about half of the lesions were confirmed by histopathology. The others
  rely on follow-up, expert consensus or confocal microscopy.
- **Closed set.** The model always answers with one of seven classes. It cannot recognise other
  diseases, healthy skin or images that are not dermoscopic.
- **No clinical validation.** The system was not tested with doctors or patients.

## 11. Recommendation

{display_name(key)} is recommended for the demo app ({best['reason']}). {"It should be presented together with the targets it misses." if missed else "It meets all project targets on the test set."}
Any use beyond a demo would need external and clinical validation.

---
Seed {cfg['seed']}, split `{info['splits_hash']}`, PyTorch {info['torch']}, Python {info['python']}. All
settings: `results/run_info.json`.
"""]
    return "\n".join(parts)


def slides(table, best, info, per_class, matrix, extra, **_) -> str:
    key, m = best["key"], best["metrics"]
    custom = table[table["model"] == "custom_cnn"]
    transfer = table[table["model"] != "custom_cnn"]
    met = [TARGET_NAMES[k] for k, t in best["targets"].items() if t["met"]]
    missed = [TARGET_NAMES[k] for k, t in best["targets"].items() if not t["met"]]
    strong, weak = per_class.sort_values("f1").iloc[-1], per_class.sort_values("f1").iloc[0]
    small = table.sort_values("size_mb").iloc[0]
    points = [
        f"**Best model: {display_name(key)}**, chosen on validation data. Test accuracy "
        f"{m['accuracy']:.1%}, macro-F1 {m['macro_f1']:.3f}, ROC-AUC {m['macro_roc_auc']:.3f}.",
        f"**Targets:** met: {', '.join(met) or 'none'}. Not met: {', '.join(missed) or 'none'}.",
    ]
    if len(custom) and len(transfer):
        gap = transfer["macro_f1"].max() - custom["macro_f1"].iloc[0]
        points.append(
            f"**Transfer learning against the custom CNN:** the best transfer model is "
            f"{abs(gap):.3f} macro-F1 {'above' if gap >= 0 else 'below'} the custom CNN under "
            "identical conditions.")
    points += [
        f"**Melanoma:** {matrix.loc['mel', 'mel']} of {matrix.loc['mel'].sum()} test images found "
        f"(recall {m['melanoma_recall']:.1%}).",
        f"**Accuracy is not enough:** F1 ranges from {weak['f1']:.3f} ({weak['class']}) to "
        f"{strong['f1']:.3f} ({strong['class']}).",
        f"**Efficiency:** the smallest model is {display_name(small['model'])} with "
        f"{small['size_mb']:.0f} MB and {small['latency_ms']:.0f} ms per image on a CPU.",
        f"**Honest confidence:** calibration error (ECE) {best['ece_before']:.3f} before and "
        f"{best['ece_after']:.3f} after temperature scaling.",
    ]
    rows = [[f"**{display_name(r['model'])}**" if r["model"] == key else display_name(r["model"]),
             f"{r['accuracy']:.1%}", f"{r['macro_f1']:.3f}", f"{r['macro_roc_auc']:.3f}",
             f"{r['melanoma_recall']:.1%}",
             # size and speed were not measured for the improvement rounds
             f"{r['size_mb']:.0f}" if "size_mb" in r else "-",
             f"{r['latency_ms']:.0f}" if "latency_ms" in r else "-"]
            for source in (table, extra) if source is not None for _, r in source.iterrows()]
    return f"""# Results for the slides

{_banner(info)}## Table

{md_table(["Model", "Accuracy", "Macro-F1", "ROC-AUC", "Melanoma recall", "Size (MB)", "CPU (ms)"], rows)}

Test set of {info['leakage_check']['images']['test']:,} images. No lesion appears in more than one split.

## Takeaways

{chr(10).join("- " + point for point in points)}

## Figures to show

- `figures/model_comparison.png`: all models side by side
- `figures/confusion_matrix_best_model.png`: which classes get mixed up
- `figures/accuracy_vs_cost.png`: accuracy against size and speed
- `figures/gradcam/correct.png`: where the model looks

## Disclaimer slide

DermaLens is an academic screening-support demo, not a medical device. It was not clinically validated.
"""
