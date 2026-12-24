import csv
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--reports-dir", default=None)
    args = parser.parse_args()
    project_root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    results = Path(args.results_dir).resolve() if args.results_dir else project_root / "results"
    reports = Path(args.reports_dir).resolve() if args.reports_dir else project_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    all_metrics = results / "all_models_test_metrics.csv"
    if not all_metrics.exists():
        evaluation = reports / "evaluation_report.md"
        evaluation.write_text(
            "# Evaluation Report\n\n"
            "**Status:** Not trained yet. No results, metrics, or figures have been fabricated.\n\n"
            "## Final-test reporting\n\n"
            "Populate this report only after test-set evaluation in the Colab notebook.\n\n"
            "## Limitations\n\n"
            "- Dermoscopic images may not represent real-world acquisition conditions.\n"
            "- Dataset sampling and class imbalance may introduce bias.\n"
            "- This is academic screening support, not a medical device.\n",
            encoding="utf-8",
        )
        slides = reports / "results_for_slides.md"
        slides.write_text(
            "# Results for Slides\n\n"
            "**Placeholder:** Training has not run. Reported targets are goals, not observed results.\n",
            encoding="utf-8",
        )
        print("No metrics were found; placeholders written.")
        return
    import pandas as pd
    metrics = pd.read_csv(all_metrics)
    header = "| " + " | ".join(str(column) for column in metrics.columns) + " |"
    separator = "| " + " | ".join("---" for _ in metrics.columns) + " |"
    rows = [
        "| " + " | ".join("" if pd.isna(value) else str(value) for value in record) + " |"
        for record in metrics.itertuples(index=False, name=None)
    ]
    markdown_table = "\n".join([header, separator] + rows)
    lines = [
        "# DermaLens Evaluation Report",
        "",
        "## Final test metrics",
        "",
        markdown_table,
        "",
        "## Comparison targets",
        "",
        "| Goal | Target | Status after training |",
        "|---|---:|---|",
    ]
    targets = {
        "accuracy": 0.85,
        "macro_f1": 0.75,
        "macro_auc": 0.95,
    }
    for metric, target in targets.items():
        if metric in metrics:
            observed = metrics[metric].max()
            lines.append(
                f"| {metric} | {target:.2f} | {'Met' if observed >= target else 'Missed'} "
                f"(best observed {observed:.4f}) |"
            )
    if "val_melanoma_recall" in metrics:
        observed = metrics["val_melanoma_recall"].max()
        lines.append(
            f"| melanoma recall | 0.75 | {'Met' if observed >= 0.75 else 'Missed'} "
            f"(best validation observed {observed:.4f}) |"
        )
    lines.extend([
        "",
        "## Honest limitations",
        "",
        "- These results describe the test partition and must not be interpreted as clinical performance.",
        "- Rare classes may have weak recall and precision.",
        "- HAM10000 domain and acquisition bias can limit external validity.",
        "- DermaLens is academic screening support, not a medical device.",
    ])
    (reports / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    slide_lines = [
        "# Results for Slides",
        "",
        "## Comparison summary",
        "",
        markdown_table,
        "",
        "Use the generated ROC, PR, confusion-matrix, reliability, training-curve, "
        "and size/latency charts in `results/`.",
    ]
    (reports / "results_for_slides.md").write_text("\n".join(slide_lines), encoding="utf-8")
    print(f"Wrote reports from observed metrics in {all_metrics}")


if __name__ == "__main__":
    main()
