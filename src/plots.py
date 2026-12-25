"""All figures for the report. Colours are a colour-blind-checked palette."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from sklearn.metrics import roc_curve

from src.data import FULL_NAMES
from src.models import display_name

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MAIN, SECOND = SERIES[0], SERIES[1]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f6fa", "#9dc8f7", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False,
})


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def _bars(axis, names: list[str], values: np.ndarray, text: list[str], errors=None) -> None:
    """Horizontal bars in one colour, first name on top, value at the end of each bar."""
    y = np.arange(len(names))[::-1]
    axis.barh(y, values, height=0.55, color=MAIN)
    ends = np.asarray(values, dtype=float)
    if errors is not None:
        low, high = errors
        axis.errorbar(values, y, xerr=[np.maximum(values - low, 0), np.maximum(high - values, 0)],
                      fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        ends = np.maximum(ends, high)
    for position, end, label in zip(y, ends, text):
        axis.annotate(label, (end, position), xytext=(5, 0), textcoords="offset points",
                      va="center", color=INK, fontsize=9)
    axis.set_yticks(y, names)
    axis.grid(axis="y", visible=False)
    axis.spines["bottom"].set_visible(False)


# ---------------------------------------------------------------- data exploration
def class_distribution(meta: pd.DataFrame, classes: list[str], path: Path) -> None:
    counts = meta["dx"].value_counts().reindex(classes).sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(8, 3.6))
    _bars(axis, [f"{FULL_NAMES[c]} ({c})" for c in counts.index], counts.to_numpy(),
          [f"{n:,}  ({n / counts.sum():.1%})" for n in counts])
    axis.set_xlim(0, counts.max() * 1.2)
    axis.set_title(f"Images per class ({counts.sum():,} in total)")
    axis.set_xlabel("Images")
    _save(figure, path)


def split_distribution(splits: dict[str, pd.DataFrame], classes: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True, layout="constrained")
    for axis, (name, frame) in zip(axes, splits.items()):
        counts = frame["dx"].value_counts().reindex(classes).to_numpy()
        _bars(axis, classes, 100 * counts / counts.sum(), [f"{n:,}" for n in counts])
        axis.set_xlim(0, 85)
        axis.set_title(f"{name}: {len(frame):,} images")
        axis.set_xlabel("% of split (label = images)")
    _save(figure, path)


def sample_grid(dataset, frame: pd.DataFrame, classes: list[str], path: Path, seed: int,
                columns: int = 5) -> None:
    rng = np.random.RandomState(seed)
    figure, axes = plt.subplots(len(classes), columns, figsize=(columns * 1.7, len(classes) * 1.8),
                                layout="constrained")
    for row, dx in zip(axes, classes):
        indices = np.flatnonzero(frame["dx"] == dx)
        chosen = rng.choice(indices, min(columns, len(indices)), replace=False)
        for axis in row:
            axis.axis("off")
        for axis, index in zip(row, chosen):
            axis.imshow(dataset.image(index))
        row[0].set_title(FULL_NAMES[dx])
    _save(figure, path)


def metadata_summary(meta: pd.DataFrame, classes: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    ages = [meta.loc[meta["dx"] == c, "age"].dropna() for c in classes]
    axes[0].boxplot(ages, tick_labels=classes, widths=0.5, patch_artist=True, showfliers=False,
                    boxprops={"facecolor": "#cce3fd", "edgecolor": MAIN},
                    medianprops={"color": INK}, whiskerprops={"color": MAIN},
                    capprops={"color": MAIN})
    axes[0].set_title("Patient age by class")
    axes[0].set_ylabel("Age (years)")
    axes[0].grid(axis="x", visible=False)
    sex = pd.crosstab(meta["dx"], meta["sex"].fillna("unknown"), normalize="index").reindex(classes)
    left = np.zeros(len(classes))
    y = np.arange(len(classes))[::-1]
    for colour, name in zip(SERIES, [c for c in ("male", "female") if c in sex]):
        axes[1].barh(y, 100 * sex[name], left=left, height=0.55, color=colour, label=name,
                     edgecolor="white", linewidth=1.5)
        left += 100 * sex[name].to_numpy()
    axes[1].set_yticks(y, classes)
    axes[1].set_title("Sex by class (rest: unknown)")
    axes[1].set_xlabel("% of images")
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    places = meta["localization"].fillna("unknown").value_counts()
    _bars(axes[2], list(places.index), places.to_numpy(), [f"{n:,}" for n in places])
    axes[2].set_xlim(0, places.max() * 1.15)
    axes[2].set_title("Images by body location")
    _save(figure, path)


# ---------------------------------------------------------------- model comparison
def comparison_bars(table: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True, layout="constrained")
    names = [display_name(m) for m in table["model"]]
    for axis, (metric, title) in zip(axes, (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"),
                                            ("macro_roc_auc", "Macro ROC-AUC"))):
        errors = None
        if f"{metric}_low" in table:
            errors = (table[f"{metric}_low"].to_numpy(), table[f"{metric}_high"].to_numpy())
            title += " (line = 95% interval)"
        values = table[metric].to_numpy()
        _bars(axis, names, values, [f"{v:.3f}" for v in values], errors)
        axis.set_xlim(0, 1.15)
        axis.set_xticks(np.arange(0, 1.01, 0.2))
        axis.set_title(title)
    _save(figure, path)


def training_curves(histories: dict[str, pd.DataFrame], path: Path) -> None:
    figure, axes = plt.subplots(2, len(histories), figsize=(3.1 * len(histories), 5.4),
                                sharey="row", squeeze=False, layout="constrained")
    for column, (name, history) in enumerate(histories.items()):
        loss, score = axes[:, column]
        loss.plot(history["epoch"], history["train_loss"], color=MAIN, lw=2, label="train")
        loss.plot(history["epoch"], history["val_loss"], color=SECOND, lw=2, label="validation")
        score.plot(history["epoch"], history["val_macro_f1"], color=SECOND, lw=2)
        best = history.loc[history["val_macro_f1"].idxmax()]
        score.plot(best["epoch"], best["val_macro_f1"], "o", ms=8, color=SECOND, mec="white", mew=2)
        score.annotate(f"{best['val_macro_f1']:.3f}", (best["epoch"], best["val_macro_f1"]),
                       xytext=(0, 8), textcoords="offset points", ha="center", color=INK)
        head_epochs = (history["stage"] == "head").sum()
        if 0 < head_epochs < len(history):
            for axis in (loss, score):
                axis.axvline(head_epochs + 0.5, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        loss.set_title(display_name(name))
        score.set_xlabel("Epoch")
        score.set_ylim(0, 1)
        for axis in (loss, score):
            axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    axes[0, 0].set_ylabel("Loss")
    axes[1, 0].set_ylabel("Validation macro-F1")
    axes[0, 0].legend()
    figure.supxlabel("Dashed line: backbone unfrozen.  Dot: saved checkpoint.",
                     fontsize=9, color=MUTED)
    _save(figure, path)


def _label_points(figure, axis, xs, ys, names: list[str]) -> None:
    """Write a name next to each point, at the nearest place where nothing overlaps."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    frame = axis.get_window_extent(renderer)
    points = axis.transData.transform(np.column_stack([xs, ys]))
    taken: list = []
    offsets = [(side * 9, height) for height in (0, 14, -14, 28, -28, 42, -42) for side in (1, -1)]
    for x, y, name in sorted(zip(xs, ys, names)):
        for dx, dy in offsets:
            label = axis.annotate(
                name, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                ha="left" if dx > 0 else "right", color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7} if dy else None)
            label.update_positions(renderer)
            box = Text.get_window_extent(label, renderer).expanded(1.02, 1.1)  # without the line
            free = (box.x0 >= frame.x0 and box.x1 <= frame.x1
                    and not any(box.overlaps(other) for other in taken)
                    and not any(box.contains(*point) for point in points))
            if free or (dx, dy) == offsets[-1]:
                taken.append(box)
                break
            label.remove()


def tradeoff(table: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for axis, (column, label) in zip(axes, (("size_mb", "Model size (MB)"),
                                            ("latency_ms", "CPU time per image (ms)"))):
        axis.scatter(table[column], table["accuracy"], s=80, color=MAIN, ec="white", lw=2, zorder=3)
        axis.set_xlabel(label)
        axis.set_xlim(0, table[column].max() * 1.1)
        axis.margins(y=0.25)
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Accuracy against size")
    axes[1].set_title("Accuracy against speed")
    for axis, column in zip(axes, ("size_mb", "latency_ms")):
        _label_points(figure, axis, table[column], table["accuracy"],
                      [display_name(m) for m in table["model"]])
    _save(figure, path)


# ---------------------------------------------------------------- single model
def _draw_confusion(axis, matrix: np.ndarray, classes: list[str], title: str) -> None:
    rows = matrix.sum(1, keepdims=True)
    share = np.divide(matrix, rows, out=np.zeros(matrix.shape), where=rows > 0)
    text = np.array([[f"{share[i, j]:.0%}\n{matrix[i, j]}" if matrix[i, j] else ""
                      for j in range(len(classes))] for i in range(len(classes))])
    sns.heatmap(share, annot=text, fmt="", cmap=BLUES, vmin=0, vmax=1, cbar=False, square=True,
                linewidths=1.5, linecolor="white", xticklabels=classes, yticklabels=classes,
                annot_kws={"fontsize": 7.5}, ax=axis)
    axis.set(title=title, xlabel="Predicted", ylabel="True")
    axis.tick_params(axis="y", rotation=0)


def confusion_matrix_figure(matrix: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.6, 5.6))
    _draw_confusion(axis, matrix, classes, f"{title}: row % and image count")
    _save(figure, path)


def confusion_matrices(matrices: dict[str, np.ndarray], classes: list[str], folder: Path) -> None:
    """One file per model, plus one overview with all models."""
    for name, matrix in matrices.items():
        confusion_matrix_figure(matrix, classes, display_name(name),
                                folder / f"confusion_matrix_{name}.png")
    columns = min(3, len(matrices))
    rows = -(-len(matrices) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows), squeeze=False,
                                layout="constrained")
    for axis in axes.flat[len(matrices):]:
        axis.axis("off")
    for axis, (name, matrix) in zip(axes.flat, matrices.items()):
        _draw_confusion(axis, matrix, classes, display_name(name))
    _save(figure, folder / "confusion_matrices_all.png")


def roc_curves(labels: np.ndarray, probs: np.ndarray, classes: list[str],
               per_class: pd.DataFrame, title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5.4))
    for i, (dx, auc) in enumerate(zip(classes, per_class["roc_auc"])):
        if np.isfinite(auc):
            fpr, tpr, _ = roc_curve(labels == i, probs[:, i])
            axis.plot(fpr, tpr, color=SERIES[i], lw=2, label=f"{dx}  (AUC {auc:.3f})")
    axis.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)), label="random guess (0.500)")
    axis.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    _save(figure, path)


def reliability(before: list[dict], after: list[dict], ece: tuple[float, float],
                temperature: float, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    titles = (f"Before scaling: ECE {ece[0]:.3f}", f"After scaling (T = {temperature:.2f}): ECE {ece[1]:.3f}")
    for axis, bins, title in zip(axes, (before, after), titles):
        used = [row for row in bins if row["count"]]
        axis.bar([(row["low"] + row["high"]) / 2 for row in used], [row["accuracy"] for row in used],
                 width=0.85 / len(bins), color=MAIN, label="observed accuracy")
        axis.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)), label="perfect calibration")
        axis.set(title=title, xlabel="Model confidence", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Accuracy on the test set")
    axes[0].legend(loc="upper left")
    _save(figure, path)


def gradcam_grid(items: list[dict], columns: int, title: str, path: Path) -> None:
    """items: dicts with image, overlay and caption. Shows image and overlay pairs."""
    rows = -(-len(items) // columns)
    figure, axes = plt.subplots(rows, columns * 2, figsize=(columns * 3.6, rows * 2.15),
                                squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for i, item in enumerate(items):
        row, column = divmod(i, columns)
        axes[row, column * 2].imshow(item["image"])
        axes[row, column * 2 + 1].imshow(item["overlay"])
        axes[row, column * 2].set_title(item["caption"], fontsize=9, fontweight="normal")
    figure.suptitle(title, x=0.01, ha="left", fontweight="bold")
    _save(figure, path)
