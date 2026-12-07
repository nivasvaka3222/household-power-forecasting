"""Stage 2 of the SARIMAX order search: refit the leading orders on the full pre-validation history."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from search_sarimax import grid_results, load_search_series
from household_power.config import SARIMAX_REFIT_MAXITER, SARIMAX_SHORTLIST_PATH
from household_power.models.sarimax import ORDER_COLUMNS, SEASONAL_ORDERS, candidate_orders, fit_grid_candidate


def refit_one(candidate, history):
    """Refits one shortlisted order on the full history, starting from its screening parameters."""
    order, seasonal, parameters, screen_aic = candidate
    with threadpool_limits(limits=1, user_api="blas"):
        row = fit_grid_candidate(history, order, seasonal, SARIMAX_REFIT_MAXITER, start=parameters)
    return dict(row, screen_aic=screen_aic)


def main():
    """Refits the two lowest-AIC orders of each seasonal configuration and saves the shortlist."""
    parser = argparse.ArgumentParser(description="Refit the two leading orders per seasonal configuration.")
    parser.add_argument("grid", type=Path, help="CSV from the completed grid search.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")

    grid = pd.read_csv(args.grid)
    keys = list(grid[list(ORDER_COLUMNS)].itertuples(index=False, name=None))
    expected = {order + seasonal for order, seasonal in candidate_orders()}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("The screening grid must contain exactly one result for every order.")

    # The two lowest-AIC converged orders are kept for each seasonal configuration.
    converged = grid.loc[grid["status"].eq("converged")].dropna(subset=["aic"])
    if converged[["P", "D", "Q", "period"]].drop_duplicates().shape[0] != len(SEASONAL_ORDERS):
        raise ValueError("Every seasonal configuration needs a converged candidate.")
    shortlist = converged.sort_values(["aic", *ORDER_COLUMNS]).groupby(
        ["P", "D", "Q", "period"], sort=False
    ).head(2)
    candidates = [
        ((r.p, r.d, r.q), (r.P, r.D, r.Q, r.period), json.loads(r.parameters), r.aic)
        for r in shortlist.itertuples(index=False)
    ]
    history = load_search_series(0)
    path = SARIMAX_SHORTLIST_PATH
    # Candidates already refitted are reused.
    rows = []
    completed = set()
    if path.exists():
        checkpoint = pd.read_csv(path)
        screen_scores = {order + season: aic for order, season, _, aic in candidates}
        for row in checkpoint.to_dict("records"):
            key = tuple(row[col] for col in ORDER_COLUMNS)
            if key not in screen_scores or not np.isclose(row["screen_aic"], screen_scores[key]):
                raise ValueError("Existing shortlist results belong to a different search.")
            completed.add(key)
            rows.append(row)
    pending = [c for c in candidates if c[0] + c[1] not in completed]
    print(f"Refitting {len(pending)} remaining candidates on {len(history):,} hours.", flush=True)
    refit = partial(refit_one, history=history)
    for row in grid_results(refit, pending, args.workers):
        rows.append(row)
        temporary = path.with_suffix(".tmp")
        pd.DataFrame(rows).sort_values(list(ORDER_COLUMNS)).to_csv(temporary, index=False)
        temporary.replace(path)
        print(f"Saved {len(rows)}/{len(candidates)}: {row['status']} in {row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
