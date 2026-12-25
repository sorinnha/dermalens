"""Step 2: train all models, evaluate them on the test set, export the best one.

    python scripts/run_all_models.py --smoke-test    quick check, a few minutes
    python scripts/run_all_models.py                 the real run

If the run stops for any reason, start the same command again. Finished models
are skipped and an interrupted model continues after its last complete epoch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import (add_common_arguments, build_context, evaluate_models, print_plan,
                          print_summary, train_models)
from src.report import write_reports
from src.utils import run_script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--models", nargs="+", help="train only these models")
    parser.add_argument("--skip-training", action="store_true",
                        help="only repeat the evaluation of the trained models")
    args = parser.parse_args()
    ctx = build_context(args)
    models = args.models or ctx.cfg["models"]
    unknown = set(models) - set(ctx.cfg["models"])
    if unknown:
        parser.error(f"unknown models: {sorted(unknown)}. Choose from {ctx.cfg['models']}")
    if not args.skip_training:
        print_plan(ctx, models)
        train_models(ctx, models)
    best = evaluate_models(ctx)
    write_reports(ctx.out)
    print_summary(ctx, best)


if __name__ == "__main__":
    run_script(main)
