"""Benchmark forecasts: mean, naive, daily and weekly seasonal naive, and drift."""

import numpy as np
import pandas as pd

from ..config import HORIZON, HOURS_PER_DAY, HOURS_PER_WEEK
from ..evaluation import forecast_schedule

BENCHMARK_COLUMNS = ("mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift")


def benchmark_forecasts(history, horizon=HORIZON):
    """Returns the five benchmark forecasts for the hours that follow the given history."""
    if horizon < 1 or len(history) < HOURS_PER_WEEK:
        raise ValueError("Use a positive horizon and at least one week of history.")
    expected = pd.date_range(history.index[0], periods=len(history), freq="h")
    if not history.index.equals(expected) or not np.isfinite(history.to_numpy()).all():
        raise ValueError("Benchmark history must be consecutive hourly values without gaps.")

    # Drift extends the last value by the average hourly change over the history.
    # The seasonal naive forecasts repeat the last day, or the same hours one week earlier.
    last = history.iloc[-1]
    slope = (last - history.iloc[0]) / (len(history) - 1)
    leads = np.arange(1, horizon + 1)
    hours = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h")
    return pd.DataFrame(
        {
            "mean": history.mean(),
            "naive": last,
            "seasonal_naive_daily": np.resize(history.iloc[-HOURS_PER_DAY:].to_numpy(), horizon),
            "seasonal_naive_weekly": np.resize(history.iloc[-HOURS_PER_WEEK:].to_numpy(), horizon),
            "drift": last + leads * slope,
        },
        index=hours.rename("target_hour"),
    )


def rolling_benchmarks(series, target_hours, horizon=HORIZON):
    """Returns benchmark forecasts for each 24-hour block from the history before its origin."""
    schedule = forecast_schedule(target_hours, horizon)
    blocks = []
    for origin in schedule["origin"].unique():
        history = series.loc[series.index < origin]
        block = benchmark_forecasts(history, horizon)
        expected = schedule.index[schedule["origin"].eq(origin)]
        if not block.index.equals(expected):
            raise ValueError(f"Benchmark forecast is misaligned at {origin}.")
        blocks.append(block)
    return schedule.join(pd.concat(blocks))
