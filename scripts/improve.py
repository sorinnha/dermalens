"""Optional step 3: try to improve the best model if it misses a target.

    python scripts/improve.py

Up to three training rounds from configs/improvement.yaml, then test-time
augmentation (TTA) and an ensemble of the top two models. Every decision uses the
validation set. The test set is used once at the end, for the final configurations.
Everything is logged in results/experiment_log.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.calibration import fit_temperature, softmax
from src.evaluate import selection_score
from src.models import display_name
from src.pipeline import (BASELINE, add_common_arguments, build_context, finalise,
                          limit_cpu_epochs, print_summary, split_logits, test_metrics,
                          validation_metrics)
from src.report import write_reports
from src.train import train_model, training_fingerprint
from src.utils import UserError, load_config, load_json, log, run_script, with_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--rounds", default="configs/improvement.yaml")
    parser.add_argument("--force", action="store_true",
                        help="run the rounds even if all targets are already met on validation")
    args = parser.parse_args()
    ctx = build_context(args)
    base_cfg, results = ctx.cfg, ctx.out.results
    info_path = results / "run_info.json"
    if not info_path.exists():
        raise UserError("Run scripts/run_all_models.py first.")
    info = load_json(info_path)
    if info["fingerprint"] != training_fingerprint(base_cfg, ctx.data_id, ctx.pretrained):
        raise UserError("The models were trained with other settings than this command uses, so the "
                        "rounds could not be compared with them. Use the same options as for "
                        "run_all_models.py, for example --batch-size 16.")
    ranking = info["ranking"]
    arch = ranking[0]
    targets = base_cfg["evaluation"]["targets"]
    log_rows: list[dict] = []

    def score_of(metrics: dict) -> float:
        return selection_score(metrics["val_macro_f1"], metrics["val_melanoma_recall"], base_cfg)

    def targets_met(metrics: dict) -> bool:
        return all(metrics[f"val_{name}"] >= target for name, target in targets.items())

    def record(step: str, change: str, metrics: dict, kept: bool) -> bool:
        log_rows.append({"step": step, "model": arch, "change": change, **metrics,
                         "val_score": score_of(metrics), "kept": kept})
        log.info("%s | %s | val macro-F1 %.3f, melanoma recall %.3f, score %.3f | %s", step, change,
                 metrics["val_macro_f1"], metrics["val_melanoma_recall"], score_of(metrics),
                 "kept" if kept else "not kept")
        return kept

    def val_probs(run: str, model: str, tta: bool = False) -> np.ndarray:
        return softmax(split_logits(ctx, run, model, "val", tta))

    # ------------------------------------------------ training rounds
    run, run_step, kept_changes = BASELINE, "round 0", {}
    current = validation_metrics(ctx, val_probs(run, arch))
    record("round 0", "baseline", current, True)
    for number, round_ in enumerate(load_config(args.rounds)["rounds"][:3], start=1):
        if targets_met(current) and not args.force:
            log.info("All targets are met on the validation set, no further rounds needed. "
                     "Use --force to run them anyway.")
            break
        changes = {**kept_changes, **round_["set"]}
        if ctx.smoke:  # keep the smoke test short
            changes = {k: v for k, v in changes.items() if k != "training.epochs"}
        cfg = limit_cpu_epochs(with_overrides(base_cfg, changes), ctx.device)
        name = f"round{number}"
        log.info("Round %d: %s", number, round_["change"])
        train_model(arch, cfg, ctx.frames, ctx.cache_dir, ctx.run_dir(name, arch), ctx.device,
                    ctx.data_id, ctx.pretrained, ctx.restart,
                    ctx.backup / name / arch if ctx.backup else None)
        metrics = validation_metrics(ctx, val_probs(name, arch))
        if record(f"round {number}", round_["change"], metrics,
                  score_of(metrics) > score_of(current)):
            run, run_step, kept_changes, current = name, f"round {number}", changes, metrics

    # ------------------------------------------------ no training needed
    tta = validation_metrics(ctx, val_probs(run, arch, tta=True))
    tta_kept = record("TTA", "average of 8 flips and rotations", tta,
                      score_of(tta) > score_of(current))

    def ensemble(split: str) -> np.ndarray:
        """Mean of the calibrated probabilities, temperatures fitted on validation."""
        members = [(run, arch)] + [(BASELINE, other) for other in ranking[1:2]]
        return np.mean([
            softmax(split_logits(ctx, r, m, split),
                    fit_temperature(split_logits(ctx, r, m, "val"), ctx.labels("val")))
            for r, m in members], axis=0)

    ensemble_kept = False
    if len(ranking) > 1:
        both = validation_metrics(ctx, ensemble("val"))
        ensemble_kept = record("ensemble", f"{display_name(arch)} + {display_name(ranking[1])}",
                               both, score_of(both) > score_of(current))

    # ------------------------------------------------ final test report
    final = {}
    if run != BASELINE:
        final[f"{arch}_tuned"] = (run_step, softmax(split_logits(ctx, run, arch, "test")))
    if tta_kept:
        final[f"{arch}_tta" if run == BASELINE else f"{arch}_tuned_tta"] = ("TTA", softmax(split_logits(ctx, run, arch, "test", True)))
    if ensemble_kept:
        final["ensemble"] = ("ensemble", ensemble("test"))
    rows = []
    for key, (step, probs) in final.items():
        overall, _ = test_metrics(ctx, key, probs)
        rows.append({"model": key, "step": step, **overall})
        for row in log_rows:
            if row["step"] == step:
                row.update({f"test_{name}": overall[name] for name in targets})
    pd.DataFrame(log_rows).to_csv(results / "experiment_log.csv", index=False)
    extra = results / "improvement_test_metrics.csv"
    if rows:
        pd.DataFrame(rows).to_csv(extra, index=False)
    else:
        extra.unlink(missing_ok=True)
        log.info("Nothing improved the validation score. The baseline stays the final model.")

    if run != BASELINE:
        best = finalise(ctx, run, arch, f"{arch}_tuned",
                        f"validation score {score_of(current):.3f} after the improvement rounds",
                        ranking[1] if len(ranking) > 1 else None)
    else:
        best = load_json(results / "best_model.json")
    write_reports(ctx.out)
    print_summary(ctx, best)


if __name__ == "__main__":
    run_script(main)
