"""Stage 1 of the SARIMAX order search: AIC for all 588 orders on a recent training window."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from functools import partial
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from household_power.config import (
    HOURLY_MODEL_PATH, HOURLY_QUALITY_PATH, HOURS_PER_WEEK, SARIMAX_SEARCH_MAXITER,
    TARGET, VALIDATION_HOURS,
)
from household_power.models.sarimax import ORDER_COLUMNS, candidate_orders, fit_grid_candidate, grid_output_path


def load_search_series(weeks):
    """Returns the pre-validation training series, or only its last given number of weeks."""
    read_options = {"index_col": "datetime", "parse_dates": True}
    quality = pd.read_csv(HOURLY_QUALITY_PATH, **read_options)
    target = pd.read_csv(HOURLY_MODEL_PATH, **read_options)[TARGET]
    if not target.index.equals(quality.index):
        raise ValueError("Hourly values and quality flags are misaligned.")
    initial = target.loc[quality["dataset_split"].eq("train")].iloc[:-VALIDATION_HOURS].asfreq("h")
    requested_hours = weeks * HOURS_PER_WEEK
    series = initial if weeks == 0 else initial.tail(requested_hours)
    if len(series) < 4 * HOURS_PER_WEEK or (weeks and len(series) != requested_hours) or series.isna().any():
        raise ValueError("The requested window must have at least four weeks of complete hourly data.")
    return series


def fit_one(orders, series, maxiter):
    """Fits one candidate order on a single BLAS thread."""
    with threadpool_limits(limits=1, user_api="blas"):
        return fit_grid_candidate(series, *orders, maxiter)


def grid_results(run, candidates, workers):
    """Yields results from parallel worker processes as each fit finishes."""
    first_jobs = candidates[:workers]
    remaining = iter(candidates[workers:])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(run, order) for order in first_jobs}
        try:
            while running:
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    yield future.result()
                    order = next(remaining, None)
                    if order is not None:
                        running.add(pool.submit(run, order))
        finally:
            for future in running:
                future.cancel()


def main():
    """Runs the AIC grid and appends each result to a CSV, so an interrupted search resumes."""
    parser = argparse.ArgumentParser(description="Run the training-only SARIMAX AIC grid.")
    parser.add_argument("--weeks", type=int, required=True, help="Recent search weeks, or 0 for all.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--maxiter", type=int, default=SARIMAX_SEARCH_MAXITER)
    args = parser.parse_args()
    if args.weeks < 0 or args.workers < 1 or args.maxiter < 1:
        parser.error("Use non-negative weeks and positive workers and maxiter.")

    series = load_search_series(args.weeks)
    path = grid_output_path(series.index, args.maxiter)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Orders already saved are skipped.
    completed = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                completed.add(tuple(int(row[col]) for col in ORDER_COLUMNS))
    pending = [(order, seasonal) for order, seasonal in candidate_orders()
               if order + seasonal not in completed]
    print(f"{series.index[0]} to {series.index[-1]} ({len(series):,} hours)", flush=True)
    print(f"{len(pending)} remaining fits. Saving to {path.name}", flush=True)
    if not pending:
        return

    run = partial(fit_one, series=series, maxiter=args.maxiter)
    for i, record in enumerate(grid_results(run, pending, args.workers), start=1):
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(record))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(record)
        if i % 12 == 0 or i == len(pending):
            print(f"Saved {i}/{len(pending)} pending fits.", flush=True)


if __name__ == "__main__":
    main()
