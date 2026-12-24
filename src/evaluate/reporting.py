import json
from pathlib import Path
from typing import Iterable


def save_confusion_matrix(
    confusion_matrix,
    class_names: Iterable[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray(confusion_matrix)
    names = list(class_names)
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def reliability_diagram(targets, probabilities, class_names, output_path, title="Reliability diagram") -> float:
    import matplotlib.pyplot as plt
    import numpy as np

    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities[np.arange(len(probabilities)), predictions]
    correct = predictions == targets
    bins = np.linspace(0.0, 1.0, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    accuracies = np.zeros(9)
    average_confidences = np.zeros(9)
    ece = 0.0
    for index in range(9):
        mask = (confidences > bins[index]) & (confidences <= bins[index + 1])
        if mask.any():
            accuracies[index] = correct[mask].mean()
            average_confidences[index] = confidences[mask].mean()
            ece += mask.mean() * abs(accuracies[index] - average_confidences[index])

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.plot(average_confidences, accuracies, marker="o", label="Model")
    axis.set(xlabel="Confidence", ylabel="Accuracy", title=f"{title} (ECE={ece:.4f})")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return float(ece)


def save_comparison_charts(metrics_csv: str | Path, output_dir: str | Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.read_csv(metrics_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "size_mb", "cpu_inference_ms_batch1"]:
        if metric not in frame:
            continue
        fig, axis = plt.subplots(figsize=(9, 5))
        frame.sort_values(metric, ascending=False).plot(
            x="model",
            y=metric,
            kind="bar",
            ax=axis,
            legend=False,
        )
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("Model")
        axis.set_ylabel(metric)
        fig.tight_layout()
        fig.savefig(output_dir / f"{metric}_comparison.png", dpi=180)
        plt.close(fig)


def save_roc_and_pr_curves(
    targets,
    probabilities,
    class_names: Iterable[str],
    output_dir: str | Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    names = list(class_names)
    for index, name in enumerate(names):
        binary_targets = targets == index
        try:
            false_positive, true_positive, _ = roc_curve(binary_targets, probabilities[:, index])
            roc_auc = auc(false_positive, true_positive)
            fig, axis = plt.subplots()
            axis.plot(false_positive, true_positive, label=f"ROC-AUC={roc_auc:.3f}")
            axis.plot([0, 1], [0, 1], "--", color="gray")
            axis.set_title(f"{name} ROC")
            axis.set_xlabel("False positive rate")
            axis.set_ylabel("True positive rate")
            axis.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"roc_{name}.png", dpi=180)
            plt.close(fig)

            precision, recall, _ = precision_recall_curve(binary_targets, probabilities[:, index])
            fig, axis = plt.subplots()
            axis.plot(recall, precision)
            axis.set_title(f"{name} Precision-Recall")
            axis.set_xlabel("Recall")
            axis.set_ylabel("Precision")
            fig.tight_layout()
            fig.savefig(output_dir / f"pr_{name}.png", dpi=180)
            plt.close(fig)
        except ValueError:
            continue
