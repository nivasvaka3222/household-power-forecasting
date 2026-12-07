"""
Runs the full forecasting pipeline from the command line.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --skip-foundation

Outputs:
    outputs/forecasts/all_forecasts.csv
    outputs/metrics/model_comparison.csv
    outputs/figures/forecast_comparison.png
    outputs/figures/error_diagnostics.png
"""

import argparse
from pathlib import Path
import sys

import matplotlib

# Figures are written to files, so no display is needed.
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from household_power.pipeline import run_pipeline


def main():
    """Parses the command-line options and runs the pipeline."""
    parser = argparse.ArgumentParser(description="Run the household power forecasting pipeline.")
    parser.add_argument(
        "--skip-foundation", action="store_true",
        help="Skip the Chronos foundation model (for machines without PyTorch).",
    )
    args = parser.parse_args()
    run_pipeline(include_foundation=not args.skip_foundation)


if __name__ == "__main__":
    main()
