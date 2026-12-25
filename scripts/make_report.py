"""Write the reports again from the saved results, for example after editing
reports/gradcam_notes.md. Nothing is trained or evaluated.

    python scripts/make_report.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import write_reports
from src.utils import Outputs, run_script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="use 'smoke' for the smoke test results")
    for path in write_reports(Outputs(parser.parse_args().root)):
        print("Written:", path)


if __name__ == "__main__":
    run_script(main)
