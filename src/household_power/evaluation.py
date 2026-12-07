"""Forecast schedule and accuracy metrics shared by all models."""

import numpy as np
import pandas as pd

from .config import HORIZON, HOURS_PER_DAY


def forecast_schedule(hours, horizon=HORIZON):
    """Maps each target hour to its forecast origin and lead time."""
    if horizon < 1 or len(hours) == 0 or len(hours) % horizon:
        raise ValueError("Evaluation hours must contain whole forecast windows.")
    expected = pd.date_range(hours[0], periods=len(hours), freq="h")
    if not hours.equals(expected):
        raise ValueError("Evaluation hours must be consecutive and ordered.")

    return pd.DataFrame(
        {
            "origin": hours[::horizon].repeat(horizon),
            "lead_hours": np.tile(np.arange(1, horizon + 1), len(hours) // horizon),
        },
        index=hours.rename("target_hour"),
    )


def daily_mase_scale(history):
    """Returns the mean absolute 24-hour change over reliable training pairs (the MASE denominator)."""
    differences = (history - history.shift(HOURS_PER_DAY, freq="h")).abs()
    scale = differences.mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("MASE needs reliable daily pairs with a positive mean absolute change.")
    return float(scale)


def score_forecasts(actual, forecasts, scale):
    """Scores each forecast column with MAE, RMSE, MASE and Bias on hours with reliable actuals."""
    if not actual.index.is_unique or not actual.index.equals(forecasts.index):
        raise ValueError("Forecasts and actuals must have the same ordered, unique timestamps.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("MASE scale must be positive and finite.")

    valid = actual.notna()
    predictions = forecasts.loc[valid]
    if not valid.any() or predictions.shape[1] == 0:
        raise ValueError("Scoring needs reliable actuals and at least one forecast column.")
    if not np.isfinite(actual.loc[valid]).all() or not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("All models need a finite prediction for every reliable actual.")

    # Signed error is forecast minus actual. Positive bias indicates overprediction.
    errors = predictions.sub(actual.loc[valid], axis=0)
    mae = errors.abs().mean()
    return pd.DataFrame(
        {
            "MAE": mae,
            "RMSE": np.sqrt(errors.pow(2).mean()),
            "MASE": mae / scale,
            "Bias": errors.mean(),
            "Scored_hours": int(valid.sum()),
        }
    ).rename_axis("model")
