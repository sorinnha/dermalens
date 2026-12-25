"""DermaLens web app.

    streamlit run app/streamlit_app.py
    streamlit run app/streamlit_app.py -- --root smoke    shows the smoke test model
"""
from __future__ import annotations

import argparse
import html
import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import FULL_NAMES
from src.gradcam import overlay
from src.infer import RISK, RISK_LABELS, ImageError, Prediction, Predictor, read_image
from src.models import display_name
from src.utils import Outputs, load_json

arguments = argparse.ArgumentParser()
arguments.add_argument("--root", default=".")
FILES = Outputs(arguments.parse_known_args()[0].root)

TEAL, LIGHT, INK, MUTED, LINE = "#0F766E", "#A9C9C5", "#16302D", "#5B6F6C", "#E1EAE9"
RISK_STYLE = {  # text colour, background, icon
    "malignant": ("#9B1C1C", "#FDECEC", "▲"),
    "pre-malignant": ("#8A4B08", "#FEF3E2", "◆"),
    "benign": ("#11603A", "#E8F6EE", "●"),
}
CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 6rem; max-width: 1180px;}
  .brand {font-size: 2.1rem; font-weight: 700; line-height: 1.15; color: #0F766E;}
  .tagline {color: #5B6F6C; margin-bottom: .6rem;}
  .disclaimer {position: fixed; left: 0; right: 0; bottom: 0; z-index: 999990;
    background: #16302D; color: #fff; text-align: center; padding: .6rem 1rem; font-size: .9rem;}
  .result {border: 1px solid #D5E3E1; border-radius: .6rem; padding: 1.1rem 1.3rem;}
  .result .name {font-size: 1.6rem; font-weight: 700; line-height: 1.25;}
  .result .row {display: flex; flex-wrap: wrap; gap: .4rem 2.2rem; margin-top: .8rem;}
  .result .value {font-size: 1.35rem; font-weight: 600;}
  .result .label {color: #5B6F6C; font-size: .85rem;}
  .badge {display: inline-block; border-radius: 1rem; padding: .15rem .75rem; font-weight: 600;
    font-size: .9rem; margin-top: .5rem;}
</style>
"""


# ---------------------------------------------------------------- loading
def available_models() -> dict[str, tuple[Path, Path]]:
    """Exported models: the best one first, then the runner-up if it was exported."""
    found = {}
    for weights, config in (("best_model.pt", "model_config.json"),
                            ("runner_up.pt", "runner_up_config.json")):
        paths = FILES.models / weights, FILES.models / config
        if all(path.exists() for path in paths):
            found[load_json(paths[1])["display_name"]] = paths
    return found


@st.cache_resource(max_entries=1, show_spinner="Loading the model ...")
def load_predictor(weights: Path, config: Path, changed: float) -> Predictor:
    """Only one model stays in memory. `changed` reloads it after a new export."""
    return Predictor(weights, config)


@st.cache_data(max_entries=20, show_spinner="Analysing the image ...")
def analyse(_predictor: Predictor, model_id: str, data: bytes) -> Prediction:
    """Cached, so moving the heatmap slider does not run the model again."""
    return _predictor.predict(read_image(data))


@st.cache_data
def read_table(path: Path, changed: float) -> pd.DataFrame:
    return pd.read_csv(path)


def table(name: str) -> pd.DataFrame | None:
    path = FILES.results / name
    return read_table(path, path.stat().st_mtime) if path.exists() else None


# ---------------------------------------------------------------- charts
def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=False, bargap=0.42,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="white", font_color=INK))
    figure.update_xaxes(gridcolor=LINE, zeroline=False, tickfont_color=MUTED)
    figure.update_yaxes(gridcolor=LINE, zeroline=False)
    return figure


def show(figure: go.Figure, key: str) -> None:
    st.plotly_chart(figure, width="stretch", key=key, config={"displayModeBar": False})


def probability_chart(prediction: Prediction) -> go.Figure:
    items = sorted(prediction.probabilities.items(), key=lambda item: item[1])
    figure = go.Figure(go.Bar(
        x=[p for _, p in items], orientation="h",
        y=[f"{FULL_NAMES[c].split(' / ')[0]} ({c})" for c, _ in items],  # short, for phones
        marker=dict(color=[TEAL if c == prediction.label else LIGHT for c, _ in items],
                    cornerradius=4),
        text=[f"{p:.1%}" for _, p in items], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    figure.update_xaxes(range=[0, 1.1], tickformat=".0%", tickvals=[0, .5, 1], tickangle=0)
    figure.update_yaxes(showgrid=False)
    return style(figure, 330)


def comparison_chart(data: pd.DataFrame, metric: str, best: str) -> go.Figure:
    data = data.sort_values(metric)
    errors, ends = None, data[metric]
    if f"{metric}_low" in data:
        ends = data[f"{metric}_high"]
        errors = dict(type="data", symmetric=False, array=data[f"{metric}_high"] - data[metric],
                      arrayminus=data[metric] - data[f"{metric}_low"], color=INK, thickness=1.2)
    figure = go.Figure(go.Bar(
        x=data[metric], y=[display_name(m) for m in data["model"]], orientation="h", error_x=errors,
        marker=dict(color=[TEAL if m == best else LIGHT for m in data["model"]], cornerradius=4),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    figure.add_scatter(  # the value, right of the bar and its interval
        x=ends, y=[display_name(m) for m in data["model"]], mode="text", hoverinfo="skip",
        text=[f"  {v:.3f}" for v in data[metric]], textposition="middle right", cliponaxis=False)
    figure.update_xaxes(range=[0, 1.1], tickvals=[0, .2, .4, .6, .8, 1])
    figure.update_yaxes(showgrid=False)
    return style(figure, 290)


def confusion_chart(matrix: pd.DataFrame) -> go.Figure:
    share = matrix.div(matrix.sum(axis=1).clip(lower=1), axis=0)
    figure = go.Figure(go.Heatmap(
        z=share, x=matrix.columns, y=matrix.index, text=matrix.to_numpy(), zmin=0, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, "#F3F8F7"], [0.5, "#5FA8A1"], [1, "#0B4F4A"]], showscale=False,
        texttemplate="%{text}",
        hovertemplate="True %{y}, predicted %{x}<br>%{text} images (%{z:.0%})<extra></extra>"))
    figure.update_xaxes(title="Predicted class", showgrid=False)
    figure.update_yaxes(title="True class", autorange="reversed", showgrid=False)
    return style(figure, 430)


# ---------------------------------------------------------------- tab 1
def choose_image() -> tuple[bytes, str | None] | None:
    """Return the image file and, for a sample, its true class."""
    samples = {path.name.split("_")[0]: path for path in sorted(FILES.samples.glob("*_ISIC_*.jpg"))}
    options = ["Upload an image"] + (["Use a sample image"] if samples else [])
    source = st.radio("Image source", options, horizontal=True, label_visibility="collapsed")
    if source == options[0]:
        file = st.file_uploader("Dermoscopic image (JPG or PNG)", type=["jpg", "jpeg", "png"])
        return (file.getvalue(), None) if file else None
    dx = st.selectbox("Sample from the test set", list(samples),
                      format_func=lambda c: f"{FULL_NAMES[c]} ({c})")
    return samples[dx].read_bytes(), dx


def result_card(prediction: Prediction) -> None:
    risk = RISK[prediction.label]
    colour, background, icon = RISK_STYLE[risk]
    st.markdown(f"""
<div class="result">
  <div class="label">Predicted class</div>
  <div class="name">{html.escape(FULL_NAMES[prediction.label])} ({prediction.label})</div>
  <span class="badge" style="color:{colour};background:{background}">{icon} {RISK_LABELS[risk]}</span>
  <div class="row">
    <div><div class="value">{prediction.confidence:.1%}</div><div class="label">Calibrated confidence</div></div>
    <div><div class="value">{prediction.inference_ms:.0f} ms</div><div class="label">Inference time (CPU)</div></div>
  </div>
</div>""", unsafe_allow_html=True)


def predict_tab(models: dict, selected: str | None) -> None:
    if not models:
        st.info("**Model not trained yet.** Train the models first (see README.md). The app then "
                "finds `models/best_model.pt` and `models/model_config.json` automatically.")
        return
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        choice = choose_image()
        st.caption("Only use dermoscopic images, taken with a dermatoscope. The model cannot tell "
                   "when a photo shows something else, it will still answer with one of 7 classes.")
    if choice is None:
        with right:
            st.info("Upload an image or pick a sample to see the prediction, the confidence and a "
                    "heatmap of what the model looked at.")
        return
    data, truth = choice
    image = read_image(data)
    image.thumbnail((900, 900))
    weights, config = models[selected]
    changed = weights.stat().st_mtime
    predictor = load_predictor(weights, config, changed)
    prediction = analyse(predictor, f"{weights}{changed}", data)

    with right:
        if prediction.uncertain:
            st.warning("**Low confidence, the result may be unreliable.** The model is not sure "
                       "about this image.", icon="⚠️")
        result_card(prediction)
        st.write("")
        if RISK[prediction.label] == "benign":
            st.info("A benign prediction does not rule out cancer. See a doctor about any spot that "
                    "is new, changing, itching or bleeding.")
        else:
            st.error("**Please consult a dermatologist.** This class is malignant or can become "
                     "malignant. Only a medical examination can confirm it.", icon="🩺")
        if truth:
            verdict = "correct" if truth == prediction.label else "wrong"
            st.caption(f"True class of this sample: {FULL_NAMES[truth]} ({truth}). "
                       f"The prediction is {verdict}.")

    st.subheader("What the model looked at")
    strength = st.slider("Heatmap strength", 0.0, 1.0, 0.45, 0.05)
    first, second = st.columns(2)
    first.image(image, caption="Original image", width="stretch")
    second.image(overlay(image, prediction.heatmap, strength), width="stretch",
                 caption="Grad-CAM: red areas influenced the prediction most")
    st.subheader("Probability of each class")
    show(probability_chart(prediction), "probabilities")


# ---------------------------------------------------------------- tab 2
def performance_tab() -> None:
    models = table("all_models_test_metrics.csv")
    best_path = FILES.results / "best_model.json"
    if models is None or not best_path.exists():
        st.info("**No results yet.** They appear here after `python scripts/run_all_models.py`.")
        return
    best = load_json(best_path)
    st.markdown(f"All numbers were measured on the held-out **test set**. The deployed model, "
                f"**{display_name(best['key'])}**, was chosen on the validation set.")

    st.subheader("Model comparison")
    metrics = {"Macro-F1": "macro_f1", "Accuracy": "accuracy", "ROC-AUC": "macro_roc_auc",
               "Melanoma recall": "melanoma_recall"}
    metric = st.radio("Metric", list(metrics), horizontal=True, label_visibility="collapsed")
    show(comparison_chart(models, metrics[metric], best["key"]), "comparison")
    if metric in ("Macro-F1", "Accuracy"):
        st.caption("Thin lines: 95% bootstrap interval.")
    numbers = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.",
               "macro_precision": "Macro precision", "macro_recall": "Macro recall",
               "macro_f1": "Macro-F1", "macro_roc_auc": "ROC-AUC", "macro_pr_auc": "PR-AUC",
               "melanoma_recall": "Melanoma recall"}
    st.dataframe(
        models.assign(model=models["model"].map(display_name)).sort_values("macro_f1", ascending=False),
        column_order=["model", *numbers], hide_index=True, width="stretch",
        column_config={"model": "Model", **{
            key: st.column_config.NumberColumn(label, format="%.3f") for key, label in numbers.items()}})
    extra = table("improvement_test_metrics.csv")
    if extra is not None:
        st.markdown("**After the improvement rounds** (different settings, so listed separately)")
        st.dataframe(
            extra.assign(model=extra["model"].map(display_name)),
            column_order=["model", *numbers], hide_index=True, width="stretch",
            column_config={"model": "Model", **{
                key: st.column_config.NumberColumn(label, format="%.3f")
                for key, label in numbers.items()}})

    st.subheader("Project targets")
    labels = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "macro_roc_auc": "ROC-AUC",
              "melanoma_recall": "Melanoma recall"}
    for column, (name, target) in zip(st.columns(len(best["targets"])), best["targets"].items()):
        column.metric(labels[name], f"{target['value']:.3f}", border=True)
        column.caption(f"{'✓ met' if target['met'] else '✗ not met'} (target {target['target']:.2f})")

    st.subheader("Size and speed")
    cost_figure = FILES.figures / "accuracy_vs_cost.png"
    if cost_figure.exists():
        st.image(str(cost_figure), width="stretch")
    st.dataframe(
        models.assign(model=models["model"].map(display_name)).sort_values("size_mb"), hide_index=True,
        column_order=["model", "parameters_m", "size_mb", "latency_ms", "training_minutes"],
        width="stretch", column_config={
            "model": "Model",
            "parameters_m": st.column_config.NumberColumn("Parameters (M)", format="%.2f"),
            "size_mb": st.column_config.NumberColumn("Size (MB)", format="%.1f"),
            "latency_ms": st.column_config.NumberColumn("CPU time (ms)", format="%.1f"),
            "training_minutes": st.column_config.NumberColumn("Training (min)", format="%.1f")})

    st.subheader("Results per class")
    keys = [best["key"], *(m for m in models["model"] if m != best["key"])]
    key = st.selectbox("Model", keys, format_func=display_name)
    matrix, per_class = table(f"confusion_matrix_{key}.csv"), table(f"per_class_metrics_{key}.csv")
    first, second = st.columns([1, 1.25])
    if matrix is not None:
        with first:
            show(confusion_chart(matrix.set_index("true")), "confusion")
            st.caption("Numbers are images. A darker cell means a larger share of the true class.")
    if per_class is not None:
        second.dataframe(per_class, hide_index=True, width="stretch", column_config={
            "class": "Class", "support": "Images", **{
                name: st.column_config.NumberColumn(label, format="%.3f") for name, label in (
                    ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                    ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"))}})

    figures = {
        "ROC curves": "roc_best_model.png", "Calibration": "reliability_best_model.png",
        "Training curves": "training_curves.png", "Grad-CAM, correct": "gradcam/correct.png",
        "Grad-CAM, incorrect": "gradcam/incorrect.png"}
    figures = {name: FILES.figures / file for name, file in figures.items()
               if (FILES.figures / file).exists()}
    if figures:
        st.subheader("More figures")
        name = st.selectbox("Figure", list(figures))
        st.image(str(figures[name]), width=640 if name == "ROC curves" else "stretch")


# ---------------------------------------------------------------- tab 3
def about_tab() -> None:
    st.markdown("""
#### The project
DermaLens is the final-year project **"Skin Cancer Classification using Deep Learning"**. It sorts
dermoscopic images into seven types of skin lesion, compares a custom CNN with four transfer
learning models under identical conditions, and shows which part of the image led to each prediction.

#### The seven classes""")
    st.dataframe(pd.DataFrame([{"Code": dx, "Name": name, "Risk group": RISK_LABELS[RISK[dx]]}
                               for dx, name in FULL_NAMES.items()]), hide_index=True, width="content")
    st.markdown("""
#### Method
- **Data split by lesion:** 70% training, 15% validation, 15% test. All photos of one lesion stay in
  the same part, so the test result is not inflated by near-identical images.
- **Models:** custom CNN, ResNet50, EfficientNet-B0, DenseNet121, MobileNetV2, all with the same
  image size, augmentation, optimizer, schedule, loss and seed.
- **Class imbalance:** about 67% of the images are ordinary moles, so rare classes get a higher
  weight in the loss.
- **Confidence:** temperature scaling on the validation set makes the shown percentages more honest.
- **Explanation:** Grad-CAM highlights the areas that influenced the prediction most.

#### Dataset
HAM10000 has 10,015 dermoscopic images.
Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
[doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).
Licence: CC BY-NC 4.0, non-commercial use only. The sample images in this app come from this dataset.

#### Limitations and bias
- The images come from Austria and Australia, mostly from light-skinned patients. The model may work
  worse on darker skin.
- It knows only seven classes. It cannot recognise other diseases, healthy skin or ordinary photos.
- Rare classes have few training images, so their results are less certain.
- It was tested on one dataset only, without external or clinical validation.

#### Team
Aaryan Pawar, Mohd Kaif, Rohit Soni, Swapnil Maske. Guide: Prof. Digambar Jadhav.
Department of Computer Engineering, Dr. D. Y. Patil Institute of Technology, Pimpri, Pune.
Academic year 2026-27.
""")


# ---------------------------------------------------------------- page
def guarded(section, *args) -> None:
    """Show a short message instead of a traceback. The details go to the server log."""
    try:
        section(*args)
    except ImageError as error:
        st.error(str(error))
    except Exception:
        logging.getLogger("dermalens.app").exception("Error in %s", section.__name__)
        st.error("Something went wrong here. Please try another image or reload the page.")


def main() -> None:
    st.set_page_config(page_title="DermaLens", page_icon="🔬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="disclaimer"><b>Not a medical device.</b> Academic demo only. It cannot '
                'diagnose or rule out any disease. Always ask a dermatologist.</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="brand">DermaLens</div><div class="tagline">Explainable skin lesion '
                'classification with deep learning.</div>', unsafe_allow_html=True)
    models = available_models()
    selected = next(iter(models), None)
    if any(load_json(config).get("smoke_test") for _, config in models.values()):
        st.warning("**Smoke test model.** It was trained for a minute on a few images. Its "
                   "predictions are meaningless.")
    if len(models) > 1:
        with st.sidebar:
            selected = st.radio("Model", list(models),
                                captions=["Best model", "Second best"][:len(models)])
    tabs = st.tabs(["Predict", "Model performance", "About"])
    with tabs[0]:
        guarded(predict_tab, models, selected)
    with tabs[1]:
        guarded(performance_tab)
    with tabs[2]:
        guarded(about_tab)


main()
