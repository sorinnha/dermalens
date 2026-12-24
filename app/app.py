import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.infer.predictor import DermaLensPredictor, RISK_TIERS


st.set_page_config(
    page_title="DermaLens",
    page_icon="DL",
    layout="wide",
)

st.markdown(
    """
    <style>
    .disclaimer {background:#fff3cd;border:1px solid #ffc107;padding:0.8rem;border-radius:8px;}
    .risk-high {background:#fee2e2;border-left:5px solid #dc2626;padding:0.7rem;}
    .risk-mid {background:#fef3c7;border-left:5px solid #d97706;padding:0.7rem;}
    .risk-low {background:#dcfce7;border-left:5px solid #16a34a;padding:0.7rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("DermaLens")
st.caption("Explainable skin lesion classification with deep learning.")
st.markdown(
    '<div class="disclaimer"><b>Medical disclaimer:</b> DermaLens is academic '
    "screening support, not a medical device or a diagnosis. It must not replace "
    "a qualified dermatologist. If you have a concerning lesion, seek professional care.</div>",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    return DermaLensPredictor(
        ROOT / "models" / "best_model.pt",
        ROOT / "models" / "model_config.json",
    )


try:
    predictor = load_predictor()
    model_ready = True
except FileNotFoundError:
    predictor = None
    model_ready = False

tabs = st.tabs(["Predict", "Model Performance", "About"])

with tabs[0]:
    st.subheader("Predict a lesion")
    if not model_ready:
        st.warning("Model not trained yet. Please add models/best_model.pt and models/model_config.json.")
    else:
        uploaded = st.file_uploader(
            "Upload a dermoscopic image",
            type=["jpg", "jpeg", "png"],
            help="A clear dermoscopic image is preferred.",
        )
        sample_dir = ROOT / "app" / "samples"
        sample_files = sorted(sample_dir.glob("*")) if sample_dir.exists() else []
        sample_name = st.selectbox(
            "Or choose a sample",
            ["None"] + [path.name for path in sample_files],
        )
        image = None
        source_name = None
        if uploaded is not None:
            from PIL import Image

            try:
                image = Image.open(uploaded).convert("RGB")
                source_name = uploaded.name
            except Exception as exc:
                st.error(f"Could not read the uploaded image: {exc}")
        elif sample_name != "None":
            from PIL import Image

            source_path = sample_dir / sample_name
            image = Image.open(source_path).convert("RGB")
            source_name = sample_name

        if image is not None:
            import numpy as np
            import torch

            left, middle, right = st.columns([1, 1, 1])
            left.image(image, caption=source_name, use_container_width=True)
            prediction = predictor.predict(image)
            probabilities, predicted, confidence, elapsed_ms, entropy = prediction
            try:
                from src.gradcam.gradcam import GradCAM

                tensor = predictor.preprocess(image)
                cam = GradCAM(predictor.model)
                heatmap = cam.generate(tensor)
                cam.close()
                from PIL import Image

                heatmap_image = Image.fromarray(heatmap).resize(image.size, Image.Resampling.BILINEAR)
                heatmap_array = np.asarray(heatmap_image)
                original_array = np.asarray(image.convert("RGB"))
                overlay = (0.55 * original_array + 0.45 * np.stack(
                    [heatmap_array, np.zeros_like(heatmap_array), np.full_like(heatmap_array, 32)],
                    axis=-1,
                ).astype(np.uint8)).clip(0, 255).astype(np.uint8)
                middle.image(overlay, caption="Grad-CAM", use_container_width=True)
            except Exception as exc:
                middle.info(f"Grad-CAM unavailable: {exc}")
            right.metric("Predicted class", predicted)
            right.metric("Calibrated confidence", f"{confidence:.1%}")
            right.caption(f"CPU inference: {elapsed_ms:.1f} ms")

            tier = RISK_TIERS[predicted]
            risk_class = "risk-high" if tier == "Higher concern" else "risk-mid" if tier == "Intermediate concern" else "risk-low"
            right.markdown(
                f'<div class="{risk_class}"><b>Risk tier:</b> {tier}</div>',
                unsafe_allow_html=True,
            )

            if predicted in {"mel", "bcc", "akiec"}:
                st.warning("Please advise a dermatologist for evaluation.")
            if confidence < 0.60:
                st.warning("Confidence is below 60%. This prediction is uncertain.")
            if entropy > 1.60:
                st.warning("The probabilities are highly spread; the model is uncertain.")

            try:
                import plotly.graph_objects as go

                names = list(probabilities.keys())
                values = [probabilities[name] for name in names]
                fig = go.Figure(go.Bar(x=values, y=names, orientation="h"))
                fig.update_layout(
                    xaxis=dict(range=[0, 1], title="Probability"),
                    yaxis=dict(title="Lesion type"),
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.bar_chart(probabilities)
            st.info(
                "Non-dermoscopic or out-of-distribution images cannot be reliably detected "
                "by this app."
            )

with tabs[1]:
    st.subheader("Model Performance")
    metrics_path = ROOT / "results" / "all_models_test_metrics.csv"
    if not metrics_path.exists():
        st.info("Results are not available yet. No metrics have been trained or fabricated.")
    else:
        import pandas as pd

        st.dataframe(pd.read_csv(metrics_path), use_container_width=True)
    st.caption(
        "Final test metrics should be viewed only for reporting after validation-based model selection."
    )

with tabs[2]:
    st.subheader("About DermaLens")
    st.write(
        "DermaLens compares a custom CNN with ResNet50, EfficientNet-B0, "
        "DenseNet121, and MobileNetV2 for seven-class HAM10000 skin-lesion classification."
    )
    st.markdown(
        "- Dataset: Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset "
        "(2018), licensed under CC BY-NC 4.0.\n"
        "- Method: lesion-ID group splits, class-weighted training, validation macro-F1, "
        "temperature scaling, and Grad-CAM.\n"
        "- Limitations: class imbalance, acquisition bias, weak rare classes, and "
        "possible domain shift.\n"
        "- Team: Aaryan Pawar, Mohd Kaif, Rohit Soni, Swapnil Maske.\n"
        "- Guide: Prof. Digambar Jadhav.\n"
        "- Institution: Dr. D. Y. Patil Institute of Technology, Pimpri, Pune.\n"
        "- Academic Year: 2026-27."
    )
