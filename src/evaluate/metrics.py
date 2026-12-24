from typing import Dict, Iterable


def calculate_metrics(
    targets,
    probabilities,
    class_names: Iterable[str],
) -> Dict:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        roc_auc_score,
        average_precision_score,
    )

    names = list(class_names)
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=list(range(len(names))), zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(
            precision_recall_fscore_support(targets, predictions, average="weighted", zero_division=0)[0]
        ),
        "weighted_recall": float(
            precision_recall_fscore_support(targets, predictions, average="weighted", zero_division=0)[1]
        ),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
    }
    try:
        targets_one_hot = np.eye(len(names))[targets]
        metrics["macro_auc"] = float(
            roc_auc_score(targets_one_hot, probabilities, average="macro", multi_class="ovr")
        )
        metrics["weighted_auc"] = float(
            roc_auc_score(targets_one_hot, probabilities, average="weighted", multi_class="ovr")
        )
        metrics["macro_pr_auc"] = float(
            average_precision_score(targets_one_hot, probabilities, average="macro")
        )
    except ValueError:
        metrics["macro_auc"] = None
        metrics["weighted_auc"] = None
        metrics["macro_pr_auc"] = None

    per_class_auc = {}
    per_class_pr_auc = {}
    try:
        for index, name in enumerate(names):
            binary_targets = targets == index
            if len(np.unique(binary_targets)) == 2:
                per_class_auc[name] = float(
                    roc_auc_score(binary_targets, probabilities[:, index])
                )
                per_class_pr_auc[name] = float(
                    average_precision_score(binary_targets, probabilities[:, index])
                )
    except ValueError:
        pass

    per_class = []
    for index, name in enumerate(names):
        per_class.append(
            {
                "class": name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "roc_auc": per_class_auc.get(name),
                "pr_auc": per_class_pr_auc.get(name),
            }
        )
    metrics["per_class"] = per_class
    metrics["confusion_matrix"] = confusion_matrix(
        targets, predictions, labels=list(range(len(names)))
    ).tolist()
    return metrics


def bootstrap_ci(
    targets,
    probabilities,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    predictions = np.asarray(probabilities).argmax(axis=1)
    accuracy_values = []
    macro_f1_values = []
    indices = np.arange(len(targets))
    alpha = (1.0 - confidence) / 2.0
    for _ in range(samples):
        sample = rng.choice(indices, size=len(indices), replace=True)
        accuracy_values.append(accuracy_score(targets[sample], predictions[sample]))
        macro_f1_values.append(
            f1_score(targets[sample], predictions[sample], average="macro", zero_division=0)
        )
    return {
        "accuracy": {
            "point": float(accuracy_score(targets, predictions)),
            "lower": float(np.quantile(accuracy_values, alpha)),
            "upper": float(np.quantile(accuracy_values, 1.0 - alpha)),
        },
        "macro_f1": {
            "point": float(f1_score(targets, predictions, average="macro", zero_division=0)),
            "lower": float(np.quantile(macro_f1_values, alpha)),
            "upper": float(np.quantile(macro_f1_values, 1.0 - alpha)),
        },
    }
