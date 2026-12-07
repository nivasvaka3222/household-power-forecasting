"""Feature construction for the direct 24-hour feature-based models."""

import numpy as np
import pandas as pd

from .config import DAYS_PER_WEEK, HOURS_PER_DAY, HOURS_PER_WEEK, MEASURED, TARGET


FEATURE_GROUPS = {
    "lags": ["power_origin_lag_1", "power_origin_lag_2", "power_target_lag_24", "power_target_lag_168"],
    "rolling": ["power_mean_24", "power_sd_24", "power_mean_168", "power_sd_168"],
    "calendar": [
        "hour_sin", "hour_cos", "hour_sin_2", "hour_cos_2",
        "weekday_sin", "weekday_cos", "is_weekend", "month_sin", "month_cos",
    ],
    "electrical": [
        f"{column}_{suffix}" for column in MEASURED for suffix in ("origin_lag_1", "target_lag_24")
    ],
}


def direct_features(history, schedule):
    """Builds one feature row per target hour from information available before its forecast origin."""
    target_hours = schedule.index
    origins = pd.DatetimeIndex(schedule["origin"])
    leads = schedule["lead_hours"].to_numpy()
    if not ((leads >= 1) & (leads <= HOURS_PER_DAY)).all():
        raise ValueError("Direct features require leads within one day.")
    if not target_hours.equals(origins + pd.to_timedelta(leads - 1, unit="h")):
        raise ValueError("Target hours do not match the forecast origins and leads.")
    expected = pd.date_range(history.index[0], periods=len(history), freq="h")
    if not history.index.equals(expected):
        raise ValueError("Feature history must have consecutive hourly timestamps.")

    # Reference hours: the last completed hour, and the target hour one day and one week earlier.
    last_hour = origins - pd.Timedelta(hours=1)
    previous_day = target_hours - pd.Timedelta(hours=HOURS_PER_DAY)
    previous_week = target_hours - pd.Timedelta(hours=HOURS_PER_WEEK)
    power = history[TARGET]
    features = pd.DataFrame(
        {
            "power_origin_lag_1": power.reindex(last_hour).to_numpy(),
            "power_origin_lag_2": power.reindex(last_hour - pd.Timedelta(hours=1)).to_numpy(),
            "power_target_lag_24": power.reindex(previous_day).to_numpy(),
            "power_target_lag_168": power.reindex(previous_week).to_numpy(),
        },
        index=target_hours,
    )
    # Rolling statistics end at the last completed hour.
    for window in (HOURS_PER_DAY, HOURS_PER_WEEK):
        trailing = power.rolling(window)
        features[f"power_mean_{window}"] = trailing.mean().reindex(last_hour).to_numpy()
        features[f"power_sd_{window}"] = trailing.std().reindex(last_hour).to_numpy()

    # Calendar features describe the target hour and are known in advance.
    hour_angle = 2 * np.pi * target_hours.hour / HOURS_PER_DAY
    weekday_angle = 2 * np.pi * target_hours.dayofweek / DAYS_PER_WEEK
    month_angle = 2 * np.pi * (target_hours.month - 1) / 12
    features["hour_sin"] = np.sin(hour_angle)
    features["hour_cos"] = np.cos(hour_angle)
    features["hour_sin_2"] = np.sin(2 * hour_angle)
    features["hour_cos_2"] = np.cos(2 * hour_angle)
    features["weekday_sin"] = np.sin(weekday_angle)
    features["weekday_cos"] = np.cos(weekday_angle)
    features["is_weekend"] = (target_hours.dayofweek >= 5).astype(int)
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)

    # Electrical measurements are taken from completed hours only.
    for column in MEASURED:
        features[f"{column}_origin_lag_1"] = history[column].reindex(last_hour).to_numpy()
        features[f"{column}_target_lag_24"] = history[column].reindex(previous_day).to_numpy()

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Some features are missing. Check hourly coverage and the weekly lookback.")
    return features


def weekend_calendar_features(hours):
    """Builds a weekend indicator and its interaction with the daily cycle (SARIMAX regressors)."""
    weekend = (hours.dayofweek >= 5).astype(float)
    angle = 2 * np.pi * hours.hour / HOURS_PER_DAY
    return pd.DataFrame({
        "weekend": weekend,
        "weekend_sin": weekend * np.sin(angle),
        "weekend_cos": weekend * np.cos(angle),
    }, index=hours)


def standardised_measurements(measured, reference_hours):
    """Standardises the electrical measurements with the mean and deviation of the reference hours."""
    reference = measured.loc[reference_hours]
    return (measured - reference.mean()) / reference.std()


def previous_day_measurements(measured, hours):
    """
    Returns each measurement from the same hour on the previous day.

    Each lag refers to a completed hour before a daily forecast origin.
    The initial day has no lagged history and uses the earliest available value.
    """
    return measured.reindex(hours).shift(HOURS_PER_DAY).bfill().add_suffix("_lag_24")
