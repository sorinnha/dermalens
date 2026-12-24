import argparse
import csv
import json
import shutil
import sys
from time import perf_counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


MODELS = [
    "custom_cnn",
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "mobilenetv2_100",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--root", default=None, help="Repository root (defaults to the script's parent repository)")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"], help="Override the training device")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="Models to train")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data-root", default=None, help="Override the data directory containing HAM10000 files")
    parser.add_argument("--output-dir", default=None, help="Override the results directory")
    args = parser.parse_args()

    project_root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    results_dir = Path(args.output_dir).resolve() if args.output_dir else project_root / "results"
    if not results_dir.is_absolute():
        results_dir = project_root / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    print("Starting the fair-comparison training orchestrator.")
    print(f"Project root: {project_root}")

    try:
        import torch
        import pandas as pd
        from torch.utils.data import DataLoader, WeightedRandomSampler
        from sklearn.metrics import f1_score
        from src.utils.config import load_yaml
        from src.utils.seeding import seed_everything
        from src.data.dataset import HAM10000Dataset, build_transforms
        from src.models.build_model import build_model
        from src.models.build_model import freeze_backbone, unfreeze_backbone
        from src.train.losses import compute_class_weights, get_loss
        from src.train.trainer import train_epoch, evaluate_epoch
        from src.evaluate.metrics import calculate_metrics, bootstrap_ci
        from src.evaluate.efficiency import measure_model
        from src.calibration.temperature_scaling import TemperatureScaler
        from src.evaluate.reporting import (
            reliability_diagram,
            save_comparison_charts,
            save_confusion_matrix,
            save_roc_and_pr_curves,
        )
        from src.data.splits import verify_splits
        from scripts.prepare_data import verify_cache
    except ImportError as exc:
        print(f"ML dependencies are not available here: {exc}")
        print("No training or download was performed.")
        experiment_log = results_dir / "experiment_log.csv"
        if not experiment_log.exists():
            with experiment_log.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=["round", "model", "change", "val_macro_f1", "val_melanoma_recall", "notes"]).writeheader()
        return

    config = load_yaml(config_path)
    data_root = Path(args.data_root).resolve() if args.data_root else project_root / "data"
    config["data"]["metadata_csv"] = str(
        data_root / Path(config["data"]["metadata_csv"]).name
    )
    config["data"]["image_dirs"] = [
        str(data_root / Path(path).name)
        for path in config["data"]["image_dirs"]
    ]
    config["data"]["cache_dir"] = str(
        data_root / "images_256"
        if Path(config["data"]["cache_dir"]).name == "images_256"
        else data_root / Path(config["data"]["cache_dir"]).name
    )
    config["data"]["split_dir"] = str(
        data_root / "splits"
        if Path(config["data"]["split_dir"]).name == "splits"
        else data_root / Path(config["data"]["split_dir"]).name
    )
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.workers is not None:
        config["training"]["num_workers"] = args.workers
    seed_everything(config["seed"])
    class_names = config["class_names"]
    data_dir = Path(config["data"]["cache_dir"])
    split_dir = Path(config["data"]["split_dir"])
    for required in [split_dir / "train.csv", split_dir / "val.csv", split_dir / "test.csv"]:
        if not required.exists():
            raise FileNotFoundError(f"Missing split: {required}. Run scripts/prepare_data.py first.")
    verify_splits(
        config["data"]["metadata_csv"],
        split_dir,
        seed=int(config["seed"]),
        train_fraction=float(config["split"]["train"]),
        val_fraction=float(config["split"]["val"]),
        test_fraction=float(config["split"]["test"]),
        class_names=class_names,
    )
    verify_cache(config, require_complete=True)

    train_frame = pd.read_csv(split_dir / "train.csv")
    train_dataset = HAM10000Dataset(
        split_dir / "train.csv",
        class_names,
        data_dir,
        build_transforms(config, True),
        cache_size=int(config["data"]["cache_size"]),
    )
    val_dataset = HAM10000Dataset(
        split_dir / "val.csv",
        class_names,
        data_dir,
        build_transforms(config, False),
        cache_size=int(config["data"]["cache_size"]),
    )
    test_dataset = HAM10000Dataset(
        split_dir / "test.csv",
        class_names,
        data_dir,
        build_transforms(config, False),
        cache_size=int(config["data"]["cache_size"]),
    )

    num_workers = int(config["training"]["num_workers"])
    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    if bool(config["training"].get("weighted_sampler", False)):
        counts = train_frame["dx"].value_counts()
        sample_weights = [
            1.0 / counts.get(row["dx"], 1)
            for _, row in train_frame.iterrows()
        ]
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=WeightedRandomSampler(
                sample_weights,
                num_samples=len(train_dataset),
                replacement=True,
            ),
            num_workers=num_workers,
        )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    class_weights = compute_class_weights(train_frame, class_names)
    if args.device:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if args.device == "mps" and not hasattr(torch.backends, "mps"):
            raise RuntimeError("MPS was requested but is unavailable")
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    print(f"Device: {device}")
    all_test_metrics = []
    temperature_by_model = {}
    best_artifact = None
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        print(f"Starting {model_name}")
        training_started = perf_counter()
        model = build_model(model_name, len(class_names)).to(device)
        if model_name != "custom_cnn":
            freeze_backbone(model, model_name)
        criterion = get_loss(
            config["training"]["loss"],
            class_weights,
            float(config["training"]["label_smoothing"]),
        )
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        epochs = 1 if args.smoke_test else int(config["training"]["epochs"])
        if args.smoke_test:
            train_loader = DataLoader(
                torch.utils.data.Subset(train_dataset, range(max(1, int(len(train_dataset) * 0.05)))),
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
            )
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available() and bool(config["training"]["mixed_precision"]))
        warmup_epochs = int(config["training"].get("warmup_epochs", 2))
        warmup_steps = warmup_epochs * len(train_loader)
        total_steps = epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: (
                min(1.0, (step + 1) / max(warmup_steps, 1))
                if step < warmup_steps
                else 0.5 * (
                    1.0
                    + torch.cos(
                        torch.tensor(
                            3.141592653589793
                            * (step - warmup_steps)
                            / max(total_steps - warmup_steps, 1)
                        )
                    ).item()
                )
            ),
        )
        best_macro_f1 = -1.0
        patience = 0
        checkpoint_path = models_dir / f"{model_name}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        best_melanoma_recall = -1.0
        training_history = []
        start_epoch = 0
        if checkpoint_path.exists() and not args.smoke_test:
            resumed = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(resumed["model_state_dict"])
            model.to(device)
            start_epoch = int(resumed.get("epoch", 0))
            best_macro_f1 = float(resumed.get("val_macro_f1", -1.0))
            best_melanoma_recall = float(resumed.get("val_melanoma_recall", -1.0))
            print(f"Resumed {model_name} from epoch {start_epoch}")
            if model_name != "custom_cnn" and start_epoch >= int(config["training"]["head_epochs"]):
                unfreeze_backbone(model)
                optimizer = torch.optim.AdamW(
                    (
                        {"params": [p for n, p in model.named_parameters() if p.requires_grad and ("classifier" in n.lower() or "fc" in n.lower() or "head" in n.lower())], "lr": float(config["training"]["learning_rate"])},
                        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not ("classifier" in n.lower() or "fc" in n.lower() or "head" in n.lower())], "lr": float(config["training"]["backbone_learning_rate"])},
                    ),
                    weight_decay=float(config["training"]["weight_decay"]),
                )
        for epoch in range(start_epoch, epochs):
            if model_name != "custom_cnn" and epoch == int(config["training"]["head_epochs"]):
                unfreeze_backbone(model)
                head_lr = float(config["training"]["learning_rate"])
                backbone_lr = float(config["training"]["backbone_learning_rate"])
                head_parameters = []
                backbone_parameters = []
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        lowered = name.lower()
                        if "classifier" in lowered or "fc" in lowered or "head" in lowered:
                            head_parameters.append(parameter)
                        else:
                            backbone_parameters.append(parameter)
                optimizer = torch.optim.AdamW(
                    [
                        {"params": head_parameters, "lr": head_lr},
                        {"params": backbone_parameters, "lr": backbone_lr},
                    ],
                    weight_decay=float(config["training"]["weight_decay"]),
                )
                warmup_steps = int(config["training"].get("warmup_epochs", 2)) * len(train_loader)
                total_steps = (epochs - epoch) * len(train_loader)
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lr_lambda=lambda step: (
                        min(1.0, (step + 1) / max(warmup_steps, 1))
                        if step < warmup_steps
                        else 0.5 * (
                            1.0
                            + torch.cos(
                                torch.tensor(
                                    3.141592653589793
                                    * (step - warmup_steps)
                                    / max(total_steps - warmup_steps, 1)
                                )
                            ).item()
                        )
                    ),
                )
            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler if torch.cuda.is_available() else None,
                device,
                scheduler,
            )
            val_loss, val_probabilities, val_targets = evaluate_epoch(model, val_loader, criterion, device)
            val_predictions = val_probabilities.argmax(axis=1)
            val_macro_f1 = float(f1_score(val_targets, val_predictions, average="macro", zero_division=0))
            melanoma_index = class_names.index("mel")
            melanoma_recall = float(
                ((val_predictions == melanoma_index) & (val_targets == melanoma_index)).sum()
                / max((val_targets == melanoma_index).sum(), 1)
            )
            training_history.append({
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_macro_f1": val_macro_f1,
                "val_melanoma_recall": melanoma_recall,
            })
            print(f"{model_name} epoch={epoch + 1} train_loss={train_loss:.4f} val_macro_f1={val_macro_f1:.4f}")
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_melanoma_recall = melanoma_recall
                patience = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "epoch": epoch + 1,
                    "val_macro_f1": val_macro_f1,
                    "val_melanoma_recall": melanoma_recall,
                    "class_names": class_names,
                }, checkpoint_path)
            else:
                patience += 1
                if patience >= int(config["training"]["early_stopping_patience"]):
                    print(f"Early stopping {model_name} at epoch {epoch + 1}")
                    break

        history_frame = pd.DataFrame(training_history)
        history_frame.to_csv(results_dir / f"training_history_{model_name}.csv", index=False)
        if not history_frame.empty:
            import matplotlib.pyplot as plt

            fig, axis = plt.subplots()
            axis.plot(history_frame["epoch"], history_frame["train_loss"], label="Train loss")
            axis.plot(history_frame["epoch"], history_frame["val_loss"], label="Validation loss")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Loss")
            axis.set_title(f"{model_name} training curves")
            axis.legend()
            fig.tight_layout()
            fig.savefig(results_dir / f"training_curves_{model_name}.png", dpi=180)
            plt.close(fig)

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        if args.smoke_test:
            print(f"Smoke-test checkpoint: {checkpoint_path}")
            continue
        model.eval()
        val_logits = []
        val_targets_list = []
        test_logits = []
        test_targets_list = []
        with torch.inference_mode():
            for images, targets in val_loader:
                val_logits.append(model(images.to(device)).cpu())
                val_targets_list.append(targets)
            for images, targets in test_loader:
                test_logits.append(model(images.to(device)).cpu())
                test_targets_list.append(targets)
        val_logits_tensor = torch.cat(val_logits)
        val_targets_tensor = torch.cat(val_targets_list)
        test_logits_tensor = torch.cat(test_logits)
        test_targets = torch.cat(test_targets_list).numpy()
        scaler_temperature = TemperatureScaler()
        temperature = scaler_temperature.fit(
            val_logits_tensor,
            val_targets_tensor,
            max_iter=int(config["temperature_scaling"]["max_iter"]),
            learning_rate=float(config["temperature_scaling"]["learning_rate"]),
        )
        temperature_by_model[model_name] = temperature
        test_probabilities_uncalibrated = torch.softmax(test_logits_tensor, dim=1).numpy()
        ece_before = reliability_diagram(
            test_targets,
            test_probabilities_uncalibrated,
            class_names,
            results_dir / f"reliability_before_{model_name}.png",
            title=f"{model_name} Reliability Before Temperature Scaling",
        )
        test_probabilities = scaler_temperature.calibrate(test_logits_tensor)
        metrics = calculate_metrics(test_targets, test_probabilities, class_names)
        efficiency = measure_model(model, checkpoint_path, config)
        bootstrap = bootstrap_ci(test_targets, test_probabilities, int(config["evaluation"]["bootstrap_samples"]), float(config["evaluation"]["confidence_level"]), config["seed"])
        ece_after = reliability_diagram(
            test_targets,
            test_probabilities,
            class_names,
            results_dir / f"reliability_{model_name}.png",
            title=f"{model_name} Reliability",
        )
        row = {
            "model": model_name,
            "val_macro_f1": best_macro_f1,
            "val_melanoma_recall": best_melanoma_recall,
            "training_time_seconds": round(perf_counter() - training_started, 3),
            "ece_before_temperature": round(ece_before, 6),
            "ece_after_temperature": round(ece_after, 6),
            **{key: value for key, value in metrics.items() if key not in {"per_class", "confusion_matrix"}},
            **efficiency,
        }
        all_test_metrics.append(row)
        pd.DataFrame(metrics["per_class"]).to_csv(results_dir / f"per_class_metrics_{model_name}.csv", index=False)
        pd.DataFrame([bootstrap]).to_json(results_dir / f"bootstrap_ci_{model_name}.json", orient="records")
        import numpy as np

        np.save(results_dir / f"test_targets_{model_name}.npy", test_targets)
        np.save(results_dir / f"test_probabilities_{model_name}.npy", test_probabilities)
        save_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            results_dir / f"confusion_matrix_{model_name}.png",
            title=f"{model_name} Confusion Matrix",
        )
        ece = ece_after
        save_roc_and_pr_curves(
            test_targets,
            test_probabilities,
            class_names,
            results_dir / f"curves_{model_name}",
        )
        print(f"{model_name} test ECE: {ece:.4f}")

    pd.DataFrame(all_test_metrics).to_csv(results_dir / "all_models_test_metrics.csv", index=False)
    if all_test_metrics:
        save_comparison_charts(results_dir / "all_models_test_metrics.csv", results_dir)

    selection = sorted(
        all_test_metrics,
        key=lambda row: (
            row["val_macro_f1"],
            row["val_melanoma_recall"],
            -(row["size_mb"] or float("inf")),
            -(row["cpu_inference_ms_batch1"] or float("inf")),
        ),
        reverse=True,
    )
    if selection:
        best_name = selection[0]["model"]
        print(f"Validation-selected best model: {best_name}")
        best_source = models_dir / f"{best_name}.pt"
        best_destination = models_dir / "best_model.pt"
        if best_source.exists():
            shutil.copy2(best_source, best_destination)
            model_config = {
                "architecture": best_name,
                "class_names": class_names,
                "image_size": int(config["data"]["image_size"]),
                "temperature": float(temperature_by_model.get(best_name, 1.0)),
                "threshold": None,
                "is_trained": True,
            }
            (models_dir / "model_config.json").write_text(
                json.dumps(model_config, indent=2),
                encoding="utf-8",
            )
            test_frame = pd.read_csv(split_dir / "test.csv")
            sample_dir = project_root / "app" / "samples"
            sample_dir.mkdir(parents=True, exist_ok=True)
            for class_name in class_names:
                row = test_frame[test_frame["dx"] == class_name].head(1)
                if len(row):
                    image_id = str(row.iloc[0]["image_id"])
                    source = Path(config["data"]["cache_dir"]) / f"{image_id}.jpg"
                    if source.exists():
                        shutil.copy2(source, sample_dir / f"{class_name}_{image_id}.jpg")
            try:
                from src.gradcam.gradcam import save_gradcam_grid

                best_model = build_model(best_name, len(class_names), pretrained=False).to("cpu")
                best_model.load_state_dict(torch.load(best_destination, map_location="cpu")["model_state_dict"])
                save_gradcam_grid(
                    best_model,
                    test_frame,
                    class_names,
                    config["data"]["cache_dir"],
                    build_transforms(config, False),
                    results_dir / f"gradcam_grid_{best_name}.png",
                )
            except Exception as exc:
                print(f"Grad-CAM grid could not be generated: {exc}")

    experiment_log = results_dir / "experiment_log.csv"
    if not experiment_log.exists():
        with experiment_log.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "round",
                    "model",
                    "change",
                    "val_macro_f1",
                    "val_melanoma_recall",
                    "notes",
                ],
            )
            writer.writeheader()


if __name__ == "__main__":
    main()
