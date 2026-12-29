"""Connects the parts: train all models, evaluate them, pick the best, export it."""
from __future__ import annotations

import argparse
import platform
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import plots
from src.calibration import (expected_calibration_error, fit_temperature, normalised_entropy,
                             reliability_bins, softmax)
from src.data import (LesionDataset, check_splits, eval_transform, load_frames,
                      make_loader, splits_hash, take_fraction)
from src.evaluate import (bootstrap_intervals, check_targets, compute_metrics, efficiency,
                          rank_models)
from src.gradcam import centre_share, gradcam, overlay
from src.infer import export_model
from src.models import build_model, display_name, gradcam_layer
from src.train import make_loss, make_optimizer, predict_logits, train_model
from src.utils import (ROOT, Outputs, UserError, cpu_name, get_device, load_config, load_json,
                       log, parse_overrides, resolve, save_json, seed_everything, setup_logging,
                       with_overrides)

BASELINE = "baseline"
SMOKE_SETTINGS = {
    "training.epochs": 2, "training.epochs_cpu": 2, "training.head_epochs": 1,
    "training.warmup_epochs": 1, "evaluation.latency_runs": 10, "evaluation.latency_warmup": 2,
    "evaluation.bootstrap_samples": 200, "evaluation.gradcam_per_class": 1,
}


@dataclass
class Context:
    """Everything a run needs to know."""
    cfg: dict
    out: Outputs
    device: torch.device
    frames: dict[str, pd.DataFrame]
    cache_dir: Path
    leakage: dict
    data_id: str
    pretrained: bool = True
    smoke: bool = False
    restart: bool = False
    backup: Path | None = None
    logits: dict = field(default_factory=dict)  # (key, split) -> logits

    def run_dir(self, run: str, model: str) -> Path:
        return self.out.checkpoints / run / model

    def labels(self, split: str) -> np.ndarray:
        return self.frames[split]["label"].to_numpy()


# ---------------------------------------------------------------- setup
def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="+", metavar="KEY=VALUE", dest="overrides",
                        help="change config values, e.g. --set training.lr=0.0005")
    parser.add_argument("--epochs", type=int, help="maximum number of epochs, also on CPU")
    parser.add_argument("--batch-size", type=int, help="lower this if the GPU runs out of memory")
    parser.add_argument("--workers", type=int, help="data loading processes, 0 is the safest")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], help="default: best available")
    parser.add_argument("--smoke-test", action="store_true",
                        help="quick check on 5%% of the data, writes to smoke/")
    parser.add_argument("--restart", action="store_true",
                        help="delete earlier checkpoints of these models and train again")
    parser.add_argument("--backup-dir", type=Path,
                        help="also copy checkpoints here and restore from here (Google Drive)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="do not download ImageNet weights (offline code check only)")


def build_context(args: argparse.Namespace) -> Context:
    setup_logging("smoke" if args.smoke_test else "train")
    cfg = with_overrides(load_config(args.config), parse_overrides(args.overrides))
    if args.smoke_test:
        cfg = with_overrides(cfg, SMOKE_SETTINGS)
    changes = {}
    if args.epochs:
        changes.update({"training.epochs": args.epochs, "training.epochs_cpu": args.epochs})
    if args.batch_size:
        changes["training.batch_size"] = args.batch_size
    if args.workers is not None:
        changes["training.num_workers"] = args.workers
    cfg = with_overrides(cfg, changes)
    device = get_device(args.device)
    cfg = limit_cpu_epochs(cfg, device)

    split_dir, cache_dir = resolve(cfg["data"]["split_dir"]), resolve(cfg["data"]["cache_dir"])
    frames = load_frames(cfg, split_dir, cache_dir)
    data_id = splits_hash(frames)
    if args.smoke_test:
        frames = {name: take_fraction(frame, 0.05, cfg["seed"]) for name, frame in frames.items()}
        data_id += "-smoke"
    leakage = check_splits(frames, cfg["classes"])
    log.info("Leakage check passed: lesions shared between splits = 0 (train/val/test images: %s)",
             "/".join(str(len(frame)) for frame in frames.values()))
    out = Outputs(ROOT / "smoke" if args.smoke_test else ROOT).create()
    seed_everything(cfg["seed"])
    return Context(cfg, out, device, frames, cache_dir, leakage, data_id,
                   pretrained=not args.no_pretrained, smoke=args.smoke_test, restart=args.restart,
                   backup=args.backup_dir if not args.smoke_test else None)


def limit_cpu_epochs(cfg: dict, device: torch.device) -> dict:
    if device.type != "cpu":
        return cfg
    options = cfg["training"]
    return with_overrides(cfg, {"training.epochs": min(options["epochs"], options["epochs_cpu"])})


def print_plan(ctx: Context, models: list[str]) -> None:
    options, device = ctx.cfg["training"], ctx.device
    name = torch.cuda.get_device_name() if device.type == "cuda" else cpu_name()
    log.info("Plan")
    log.info("  Device      %s (%s)", device.type, name)
    log.info("  Models      %s", ", ".join(models))
    log.info("  Image size  %d, batch size %d", ctx.cfg["data"]["image_size"], options["batch_size"])
    log.info("  Epochs      at most %d, early stopping after %d without improvement",
             options["epochs"], options["patience"])
    if device.type == "cpu" and not ctx.smoke:
        log.info("  NO GPU: epochs were cut to %d and training is very slow. Results will be "
                 "weaker.", options["epochs"])
        log.info("  Recommended: use the free GPU in notebooks/train_colab.ipynb instead.")
    if not ctx.smoke:
        minutes = sum(estimate_minutes(ctx, model) for model in models)
        log.info("  Runtime     up to about %.1f hours for the GPU/CPU work, usually less because "
                 "of early stopping", minutes / 60)


def estimate_minutes(ctx: Context, name: str) -> float:
    """Time a few training steps on random images and scale up to the full run."""
    cfg, options = ctx.cfg, ctx.cfg["training"]
    if (ctx.run_dir(BASELINE, name) / "run.json").exists() and not ctx.restart:
        return 0.0  # finished or partly finished already
    model = build_model(name, len(cfg["classes"])).to(ctx.device).train()
    optimizer = make_optimizer(model, name, options, 0)
    loss_fn = make_loss(cfg, ctx.labels("train")).to(ctx.device)
    size = cfg["data"]["image_size"]
    x = torch.randn(options["batch_size"], 3, size, size, device=ctx.device)
    y = torch.randint(len(cfg["classes"]), (options["batch_size"],), device=ctx.device)
    times = []
    for _ in range(3):
        started = time.perf_counter()
        with torch.autocast(ctx.device.type, enabled=options["amp"] and ctx.device.type == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        loss.backward()
        optimizer.step()
        loss.item()  # waits until the GPU is done
        times.append(time.perf_counter() - started)
    images = len(ctx.frames["train"]) + len(ctx.frames["val"]) / 3
    return min(times) * images / options["batch_size"] * options["epochs"] / 60


# ---------------------------------------------------------------- training
def train_models(ctx: Context, models: list[str]) -> None:
    for name in models:
        train_model(name, ctx.cfg, ctx.frames, ctx.cache_dir, ctx.run_dir(BASELINE, name),
                    ctx.device, ctx.data_id, ctx.pretrained, ctx.restart,
                    ctx.backup / BASELINE / name if ctx.backup else None)


def load_best(ctx: Context, run: str, name: str) -> torch.nn.Module:
    state = torch.load(ctx.run_dir(run, name) / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(name, len(ctx.cfg["classes"]))
    model.load_state_dict(state["model"])
    return model.to(ctx.device).eval()


def split_logits(ctx: Context, run: str, name: str, split: str, tta: bool = False) -> np.ndarray:
    """Predictions of a saved model, kept in memory so nothing is computed twice."""
    key = (run, name, split, tta)
    if key not in ctx.logits:
        loader = make_loader(ctx.frames[split], ctx.cfg, ctx.cache_dir, ctx.device, train=False)
        logits, labels = predict_logits(load_best(ctx, run, name), loader, ctx.device, tta)
        assert (labels == ctx.labels(split)).all()
        ctx.logits[key] = logits
    return ctx.logits[key]


# ---------------------------------------------------------------- evaluation
def validation_metrics(ctx: Context, probs: np.ndarray) -> dict:
    overall, _, _ = compute_metrics(ctx.labels("val"), probs, ctx.cfg["classes"])
    return {f"val_{key}": overall[key]
            for key in ("accuracy", "macro_f1", "macro_roc_auc", "melanoma_recall")}


def test_metrics(ctx: Context, key: str, probs: np.ndarray) -> tuple[dict, np.ndarray]:
    """Test metrics with intervals. Also saves the per-class table and confusion matrix."""
    cfg, settings, labels = ctx.cfg, ctx.cfg["evaluation"], ctx.labels("test")
    overall, per_class, matrix = compute_metrics(labels, probs, cfg["classes"])
    overall |= bootstrap_intervals(labels, probs.argmax(1), ctx.frames["test"]["lesion_id"].to_numpy(),
                                   len(cfg["classes"]), settings["bootstrap_samples"],
                                   settings["confidence_level"], cfg["seed"])
    per_class.to_csv(ctx.out.results / f"per_class_metrics_{key}.csv", index=False)
    pd.DataFrame(matrix, index=cfg["classes"], columns=cfg["classes"]).to_csv(
        ctx.out.results / f"confusion_matrix_{key}.csv", index_label="true")
    return overall, matrix


def evaluate_models(ctx: Context) -> dict:
    """Compare all finished models. The best one is chosen before the test set is touched."""
    cfg, out = ctx.cfg, ctx.out
    runs = {}
    for name in cfg["models"]:
        info_path = ctx.run_dir(BASELINE, name) / "run.json"
        info = load_json(info_path) if info_path.exists() else None
        if info and info["finished"]:
            runs[name] = info
        else:
            log.info("%s is not trained yet, leaving it out of the comparison", name)
    if not runs:
        raise UserError("No finished models found. Run: python scripts/run_all_models.py")
    if len({info["fingerprint"] for info in runs.values()}) > 1:
        raise UserError("The models were trained with different settings, so comparing them would "
                        "not be fair. Train them again with --restart.")

    # Results of earlier improvement rounds belong to the previous evaluation.
    for file in ("experiment_log.csv", "improvement_test_metrics.csv"):
        if (out.results / file).exists():
            (out.results / file).replace(out.results / f"old_{file}")
            log.info("Renamed %s to old_%s. Run scripts/improve.py again to renew it, finished "
                     "rounds are not trained again.", file, file)

    rows = []
    for name, info in runs.items():
        log.info("Validation metrics and speed: %s", name)
        settings = cfg["evaluation"]
        rows.append({
            "model": name, **validation_metrics(ctx, softmax(split_logits(ctx, BASELINE, name, "val"))),
            **efficiency(load_best(ctx, BASELINE, name), cfg["data"]["image_size"],
                         settings["latency_warmup"], settings["latency_runs"]),
            "training_minutes": info["training_minutes"], "epochs_run": info["epochs_run"],
            "best_epoch": info["best_epoch"],
        })
    table = pd.DataFrame(rows)
    order, reason = rank_models(table, cfg)
    log.info("Best model, chosen on validation data: %s (%s)", order[0], reason)

    matrices, test_rows = {}, []
    for name in runs:
        log.info("Test metrics: %s", name)
        overall, matrices[name] = test_metrics(ctx, name,
                                               softmax(split_logits(ctx, BASELINE, name, "test")))
        test_rows.append({"model": name, **overall})
    table = table.merge(pd.DataFrame(test_rows), on="model")
    table.to_csv(out.results / "all_models_test_metrics.csv", index=False)

    histories = {name: pd.read_csv(ctx.run_dir(BASELINE, name) / "history.csv") for name in runs}
    pd.concat([history.assign(model=name) for name, history in histories.items()]).to_csv(
        out.results / "training_history.csv", index=False)
    plots.comparison_bars(table, out.figures / "model_comparison.png")
    plots.training_curves(histories, out.figures / "training_curves.png")
    plots.tradeoff(table, out.figures / "accuracy_vs_cost.png")
    plots.confusion_matrices(matrices, cfg["classes"], out.figures)

    save_json(out.results / "run_info.json", {
        "smoke_test": ctx.smoke, "leakage_check": ctx.leakage, "splits_hash": ctx.data_id,
        "fingerprint": next(iter(runs.values()))["fingerprint"],
        "loss_version": min(info.get("loss_version", 1) for info in runs.values()),
        "pretrained": all(i["pretrained"] for n, i in runs.items() if n != "custom_cnn"),
        "class_counts": {name: frame["dx"].value_counts().reindex(cfg["classes"]).to_dict()
                         for name, frame in ctx.frames.items()},
        "training_device": sorted({info["device"] for info in runs.values()}),
        "latency_cpu": f"{cpu_name()}, {torch.get_num_threads()} threads",
        "torch": torch.__version__, "python": platform.python_version(),
        "ranking": order, "config": cfg,
    })
    export_samples(ctx)
    return finalise(ctx, BASELINE, order[0], order[0], reason,
                    order[1] if len(order) > 1 and cfg["app"]["export_runner_up"] else None)


# ---------------------------------------------------------------- the selected model
def finalise(ctx: Context, run: str, name: str, key: str, reason: str,
             runner_up: str | None) -> dict:
    """Calibration, ROC, Grad-CAM and export for the selected model."""
    cfg, out, classes = ctx.cfg, ctx.out, ctx.cfg["classes"]
    bins, labels = cfg["evaluation"]["ece_bins"], ctx.labels("test")
    test = split_logits(ctx, run, name, "test")
    temperature = fit_temperature(split_logits(ctx, run, name, "val"), ctx.labels("val"))
    raw, calibrated = softmax(test), softmax(test, temperature)
    ece = (expected_calibration_error(labels, raw, bins),
           expected_calibration_error(labels, calibrated, bins))
    per_class = pd.read_csv(out.results / f"per_class_metrics_{key}.csv")
    overall, _, matrix = compute_metrics(labels, raw, classes)
    title = display_name(key)
    plots.confusion_matrix_figure(matrix, classes, title, out.figures / "confusion_matrix_best_model.png")
    plots.reliability(reliability_bins(labels, raw, bins), reliability_bins(labels, calibrated, bins),
                      ece, temperature, out.figures / "reliability_best_model.png")
    plots.roc_curves(labels, raw, classes, per_class, f"{title}: ROC curves on the test set",
                     out.figures / "roc_best_model.png")

    # Does the "low confidence" warning in the app catch the wrong answers?
    uncertain = ((calibrated.max(1) < cfg["app"]["confidence_threshold"])
                 | (normalised_entropy(calibrated) > cfg["app"]["entropy_threshold"]))
    correct = calibrated.argmax(1) == labels
    warning = {
        "flagged_share": float(uncertain.mean()),
        "accuracy_flagged": float(correct[uncertain].mean()) if uncertain.any() else None,
        "accuracy_not_flagged": float(correct[~uncertain].mean()) if (~uncertain).any() else None,
    }
    result = {
        "key": key, "run": run, "architecture": name, "reason": reason, "runner_up": runner_up,
        "temperature": temperature, "ece_before": ece[0], "ece_after": ece[1],
        "warning": warning, "gradcam": gradcam_figures(ctx, run, name, test.argmax(1), title),
        "targets": check_targets(overall, cfg), "metrics": overall,
    }

    def export(export_run: str, arch: str, stem: str, config_name: str, t: float, best: bool) -> str:
        state = load_best(ctx, export_run, arch).state_dict()
        return export_model(state, out.models / f"{stem}.pt", out.models / config_name, {
            "architecture": arch, "temperature": t,
            "display_name": title if best else display_name(arch),
            "results_key": key if best else arch, "smoke_test": ctx.smoke}, cfg)

    exported = [export(run, name, "best_model", "model_config.json", temperature, True)]
    for stale in ("runner_up.pt", "runner_up_config.json"):
        (out.models / stale).unlink(missing_ok=True)
    if runner_up:
        t = fit_temperature(split_logits(ctx, BASELINE, runner_up, "val"), ctx.labels("val"))
        exported.append(export(BASELINE, runner_up, "runner_up", "runner_up_config.json", t, False))
    result["exported"] = exported
    save_json(out.results / "best_model.json", result)
    return result


def gradcam_figures(ctx: Context, run: str, name: str, predicted: np.ndarray, title: str) -> dict:
    """Overlays of correct and incorrect predictions per class, plus a focus score."""
    cfg, frame, labels = ctx.cfg, ctx.frames["test"], ctx.labels("test")
    model = load_best(ctx, run, name).cpu()
    layer = gradcam_layer(model, name)
    dataset = LesionDataset(frame, ctx.cache_dir, eval_transform(cfg["data"]["image_size"]))
    rng = np.random.RandomState(cfg["seed"])
    count = cfg["evaluation"]["gradcam_per_class"]

    def explain(index: int) -> np.ndarray:
        return gradcam(model, layer, dataset[index][0].unsqueeze(0))[0]

    for path in ctx.out.gradcam.glob("*.png"):
        path.unlink()
    for kind in ("correct", "incorrect"):
        items = []
        for i, dx in enumerate(cfg["classes"]):
            match = (labels == i) & ((predicted == i) == (kind == "correct"))
            for index in rng.permutation(np.flatnonzero(match))[:count]:  # random, not hand-picked
                image = dataset.image(index)
                items.append({"image": image, "overlay": overlay(image, explain(index)),
                              "caption": f"true {dx}, predicted {cfg['classes'][predicted[index]]}"})
        if items:
            plots.gradcam_grid(items, 2, f"{title}: {kind} predictions",
                               ctx.out.gradcam / f"{kind}.png")
    chosen = np.concatenate([rng.permutation(np.flatnonzero(labels == i))[:20]
                             for i in range(len(cfg["classes"]))])
    shares = np.array([centre_share(explain(index)) for index in chosen])
    right = predicted[chosen] == labels[chosen]
    return {"images": len(chosen), "centre_share": float(shares.mean()),
            "centre_share_correct": float(shares[right].mean()) if right.any() else None,
            "centre_share_incorrect": float(shares[~right].mean()) if (~right).any() else None}


def export_samples(ctx: Context) -> None:
    """One random test image per class for the app. Not picked by whether it is predicted well."""
    for path in ctx.out.samples.glob("*_ISIC_*.jpg"):
        path.unlink()
    for dx, group in ctx.frames["test"].groupby("dx"):
        row = group.sort_values("image_id").sample(1, random_state=ctx.cfg["seed"]).iloc[0]
        target = ctx.out.samples / f"{dx}_{row['image_id']}.jpg"
        if Path(row["raw_path"]).exists():
            shutil.copyfile(row["raw_path"], target)
        else:
            log.warning("Sample image not found: %s", row["raw_path"])


def print_summary(ctx: Context, best: dict) -> None:
    table = pd.read_csv(ctx.out.results / "all_models_test_metrics.csv")
    columns = ["model", "accuracy", "macro_f1", "macro_roc_auc", "melanoma_recall", "size_mb",
               "latency_ms"]
    log.info("Test results\n%s", table[columns].round(3).to_string(index=False))
    log.info("Best model: %s", best["key"])
    for name, target in best["targets"].items():
        log.info("  %-16s %.3f  target %.2f  %s", name, target["value"], target["target"],
                 "met" if target["met"] else "NOT met")
    log.info("Exported: %s", "; ".join(best["exported"]))
    log.info("Report: %s", ctx.out.reports / "evaluation_report.md")
    log.info("Figures: %s", ctx.out.figures)
    if ctx.smoke:
        log.info("This was only a smoke test. The numbers above mean nothing.")
