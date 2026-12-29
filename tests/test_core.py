"""Checks for the parts where a silent mistake would make the results wrong.

    pip install pytest
    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration import expected_calibration_error, fit_temperature, softmax
from src.data import (LesionDataset, build_cache, check_splits, eval_transform, make_loader,
                      make_splits, to_cache_image)
from src.evaluate import bootstrap_intervals, compute_metrics, rank_models
from src.gradcam import gradcam
from src.infer import ImageError, Predictor, export_model, read_image
from src.models import (DISPLAY_NAMES, build_model, gradcam_layer, head_of,
                        set_backbone_trainable)
from src.train import (FocalLoss, SmoothedCrossEntropy, class_weights, lr_factor, make_loss,
                       make_optimizer)
from src.utils import load_config, with_overrides

CFG = load_config()
CLASSES = CFG["classes"]


@pytest.fixture
def meta() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    rows, image = [], 0
    for dx, lesions in zip(CLASSES, (30, 40, 80, 12, 80, 500, 14)):
        for lesion in range(lesions):
            for _ in range(rng.randint(1, 4)):
                rows.append((f"{dx}{lesion}", f"ISIC_{image:07d}", dx))
                image += 1
    return pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx"])


# ---------------------------------------------------------------- data
def test_no_lesion_is_in_two_splits(meta):
    splits = make_splits(meta, CLASSES, 0.70, 0.15, seed=42)
    assert check_splits(splits, CLASSES, meta.sort_values("image_id").reset_index(drop=True))["passed"]
    assert len(splits["train"]) / len(meta) == pytest.approx(0.70, abs=0.02)
    for frame in splits.values():  # stratified: nv has the same share everywhere
        assert (frame["dx"] == "nv").mean() == pytest.approx((meta["dx"] == "nv").mean(), abs=0.03)


def test_split_does_not_depend_on_row_order(meta):
    first = make_splits(meta, CLASSES, 0.70, 0.15, seed=42)
    second = make_splits(meta.sample(frac=1, random_state=1), CLASSES, 0.70, 0.15, seed=42)
    for name in first:
        assert set(first[name]["image_id"]) == set(second[name]["image_id"])


def test_leakage_is_detected(meta):
    splits = make_splits(meta, CLASSES, 0.70, 0.15, seed=42)
    splits["test"] = pd.concat([splits["test"], splits["train"].head(1)])
    with pytest.raises(RuntimeError, match="LEAKAGE"):
        check_splits(splits, CLASSES)


# ---------------------------------------------------------------- training
def test_class_weights():
    labels = np.array([0] * 90 + [1] * 10)
    weights = class_weights(labels, 2)
    assert weights[1] / weights[0] == pytest.approx(9)
    assert weights[labels].mean().item() == pytest.approx(1)
    assert torch.allclose(class_weights(labels, 2, power=0), torch.ones(2))


def test_class_weights_do_not_change_the_smoothed_target():
    """The best answer for an image must not depend on how rare the other classes are."""
    weights = class_weights(np.repeat(np.arange(7), [228, 359, 769, 79, 779, 4693, 99]), 7)
    loss = SmoothedCrossEntropy(weights, 0.05)
    for label in range(7):
        target = torch.full((1, 7), 0.05 / 7)
        target[0, label] += 0.95
        logits = target.log().requires_grad_()
        loss(logits, torch.tensor([label])).backward()
        assert logits.grad.abs().max() < 1e-6  # the smoothed target is the minimum


def test_smoothed_cross_entropy_matches_pytorch_where_both_agree():
    logits, labels = torch.randn(64, 7), torch.randint(7, (64,))
    weights = torch.rand(7) + 0.1
    assert torch.allclose(SmoothedCrossEntropy(weights, 0.0)(logits, labels),
                          torch.nn.functional.cross_entropy(logits, labels, weight=weights))
    assert torch.allclose(SmoothedCrossEntropy(torch.ones(7), 0.05)(logits, labels),
                          torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.05))


def test_focal_loss_with_gamma_zero_is_cross_entropy():
    logits, labels = torch.randn(16, 7), torch.randint(7, (16,))
    weight = torch.rand(7) + 0.1
    expected = torch.nn.functional.cross_entropy(logits, labels, weight=weight)
    assert torch.isclose(FocalLoss(weight, 0.0)(logits, labels), expected)


@pytest.mark.parametrize("kind", ["weighted_ce", "focal", "sampler"])
def test_imbalance_options(kind, tmp_path):
    cfg = with_overrides(CFG, {"training.imbalance": kind, "training.num_workers": 0})
    labels = np.array([5] * 300 + [0, 1, 2, 3, 4, 6] * 5)
    loss = make_loss(cfg, labels)(torch.randn(32, 7), torch.randint(7, (32,)))
    assert torch.isfinite(loss) and loss > 0
    if kind == "sampler":
        frame = pd.DataFrame({"label": labels, "cache_row": 0})
        loader = make_loader(frame, cfg, tmp_path, torch.device("cpu"), train=True)
        drawn = labels[list(loader.sampler)]
        assert (drawn == 5).mean() < 0.3  # 91% of the data, but about 1 in 7 of the batches


def test_learning_rate_schedule():
    options = {"epochs": 30, "warmup_epochs": 2, "min_lr_factor": 0.01}
    values = [lr_factor(step, 10, options, 0) for step in range(300)]
    assert values[0] < 0.1 and max(values) > 0.95 and values[-1] < 0.02
    backbone = [lr_factor(step, 10, options, 3) for step in range(300)]
    assert set(backbone[:30]) == {0.0} and backbone[30] > 0
    assert backbone[100:] == values[100:]


@pytest.mark.parametrize("name", list(DISPLAY_NAMES))
def test_two_stage_setup(name):
    model = build_model(name)
    set_backbone_trainable(model, name, False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len(list(head_of(model, name).parameters())) == 2
    groups = make_optimizer(model, name, CFG["training"], 3).param_groups
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    rates = {g["base_lr"] for g in groups}
    assert rates == ({1e-3} if name == "custom_cnn" else {1e-3, 1e-4})


def test_custom_cnn_size():
    assert 1e6 < sum(p.numel() for p in build_model("custom_cnn").parameters()) < 4e6


# ---------------------------------------------------------------- evaluation
def test_metrics_and_bootstrap_match_sklearn():
    rng = np.random.RandomState(0)
    labels = rng.randint(7, size=400)
    logits = rng.randn(400, 7) + 2 * np.eye(7)[labels]
    overall, per_class, matrix = compute_metrics(labels, softmax(logits), CLASSES)
    predicted = logits.argmax(1)
    assert overall["macro_f1"] == pytest.approx(f1_score(labels, predicted, average="macro"))
    assert matrix.sum() == per_class["support"].sum() == 400
    interval = bootstrap_intervals(labels, predicted, np.arange(400), 7, 500, 0.95, 0)
    assert interval["accuracy_low"] < overall["accuracy"] < interval["accuracy_high"]
    assert interval["macro_f1_low"] < overall["macro_f1"] < interval["macro_f1_high"]


def test_temperature_scaling_repairs_overconfidence():
    rng = np.random.RandomState(0)
    true_logits = rng.randn(4000, 7) * 1.5
    labels = np.array([rng.choice(7, p=p) for p in softmax(true_logits)])
    overconfident = true_logits * 3
    temperature = fit_temperature(overconfident, labels)
    assert temperature == pytest.approx(3, rel=0.1)
    assert (expected_calibration_error(labels, softmax(overconfident, temperature))
            < expected_calibration_error(labels, softmax(overconfident)) / 3)


def test_ranking_uses_validation_and_prefers_small_models_in_a_tie():
    table = pd.DataFrame({
        "model": ["big", "small", "weak"], "val_macro_f1": [0.800, 0.795, 0.6],
        "val_melanoma_recall": [0.80, 0.80, 0.6], "size_mb": [90, 9, 1], "latency_ms": [50, 9, 1],
        "macro_f1": [0.7, 0.7, 0.99]})  # test metric, must be ignored
    assert rank_models(table, CFG)[0] == ["small", "big", "weak"]


@pytest.mark.parametrize("name", list(DISPLAY_NAMES))
def test_gradcam_matches_the_reference_package(name):
    package = pytest.importorskip("pytorch_grad_cam")
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    torch.manual_seed(0)
    model = build_model(name).eval()
    layer, x = gradcam_layer(model, name), torch.randn(1, 3, 224, 224)
    compared = 0
    with package.GradCAM(model=model, target_layers=[layer]) as reference:
        for i in range(len(CLASSES)):
            ours = gradcam(model, layer, x, [i])[0]
            theirs = reference(input_tensor=x, targets=[ClassifierOutputTarget(i)])[0]
            assert ours.shape == (224, 224)
            if theirs.max() > 0:  # an untrained model can have empty heatmaps
                assert np.corrcoef(ours.ravel(), theirs.ravel())[0, 1] > 0.99
                compared += 1
            if compared == 2:
                break
    assert compared


# ---------------------------------------------------------------- app
def test_app_preprocessing_equals_evaluation_preprocessing(tmp_path):
    rng = np.random.RandomState(0)
    path = tmp_path / "ISIC_0000001.png"
    Image.fromarray(rng.randint(0, 255, (450, 600, 3), dtype=np.uint8)).save(path)
    build_cache(pd.DataFrame({"image_id": [path.stem]}), {path.stem: path}, tmp_path, 256)
    dataset = LesionDataset(pd.DataFrame({"cache_row": [0], "label": [0]}), tmp_path,
                            eval_transform(224))
    app = eval_transform(224)(to_cache_image(read_image(path.read_bytes()), 256))
    assert torch.equal(dataset[0][0], app)


@pytest.mark.parametrize("limit", [0, 1000])  # stored as fp16 and as fp32
def test_exported_model_gives_the_same_answer(tmp_path, limit):
    torch.manual_seed(0)
    model = build_model("mobilenetv2_100").eval()
    cfg = with_overrides(CFG, {"app.fp16_above_mb": limit})
    export_model(model.state_dict(), tmp_path / "m.pt", tmp_path / "m.json",
                 {"architecture": "mobilenetv2_100", "temperature": 1.5}, cfg)
    predictor = Predictor(tmp_path / "m.pt", tmp_path / "m.json")
    image = Image.fromarray(np.random.RandomState(0).randint(0, 255, (300, 400, 3), np.uint8))
    prediction = predictor.predict(image)
    with torch.no_grad():
        expected = torch.softmax(model(predictor.preprocess(image))[0] / 1.5, 0).numpy()
    assert np.allclose(list(prediction.probabilities.values()), expected, atol=2e-3)
    assert prediction.heatmap.shape == (224, 224)


def test_bad_uploads_get_a_friendly_error():
    import io
    small = io.BytesIO()
    Image.new("RGB", (40, 40)).save(small, "PNG")
    for data in (b"not an image", small.getvalue()):
        with pytest.raises(ImageError):
            read_image(data)
