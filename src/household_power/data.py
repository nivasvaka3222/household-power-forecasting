"""Data download, timestamp parsing, hourly resampling and missing-value treatment."""

import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .config import DAYS_PER_WEEK, HOURS_PER_DAY, HOURS_PER_WEEK, MINUTES_PER_HOUR


def download_dataset(url, zip_path, data_path):
    """Downloads the UCI archive and extracts the raw text file."""
    urllib.request.urlretrieve(url, zip_path)
    with ZipFile(zip_path) as archive:
        archive.extract(data_path.name, data_path.parent)


def load_raw_data(data_path):
    """Loads the semicolon-separated file, reading '?' as a missing value."""
    return pd.read_csv(data_path, sep=";", na_values="?", low_memory=False)


def parse_timestamps(raw):
    """Combines Date and Time into a sorted datetime index with numeric measurements."""
    data = raw.copy()
    data["datetime"] = pd.to_datetime(
        data["Date"] + " " + data["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    data = data.dropna(subset=["datetime"]).drop(columns=["Date", "Time"])
    data = data.set_index("datetime").sort_index()
    return data.apply(pd.to_numeric, errors="coerce")


def find_missing_gaps(series):
    """Summarises each run of consecutive missing minutes."""
    missing = series.isna()
    run_id = missing.ne(missing.shift()).cumsum()
    records = pd.DataFrame({
        "timestamp": series.index[missing],
        "gap_id": run_id[missing].to_numpy(),
    })
    gaps = (
        records.groupby("gap_id")
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            missing_minutes=("timestamp", "count"),
        )
        .reset_index(drop=True)
    )
    gaps["missing_hours"] = gaps["missing_minutes"] / MINUTES_PER_HOUR
    return gaps


def resample_hourly(data, target, freq="h"):
    """Averages minute data into hourly means and records the valid minutes in each hour."""
    data = data.asfreq("min")
    hourly = data.resample(freq).mean()

    valid_minutes = data[target].resample(freq).count()
    quality = pd.DataFrame({"valid_minutes": valid_minutes})
    quality["missing_minutes"] = MINUTES_PER_HOUR - quality["valid_minutes"]
    quality["coverage_pct"] = quality["valid_minutes"] / MINUTES_PER_HOUR * 100

    # Partial bins at the dataset boundaries are dropped.
    minute_slots = data[target].resample(freq).size()
    boundary_hours = minute_slots[minute_slots < MINUTES_PER_HOUR].index
    return hourly.drop(index=boundary_hours), quality.drop(index=boundary_hours)


def historical_seasonal_imputation(series):
    """
    Fills missing hourly values from earlier observations only.

    Order of preference:
    1. Median of the same hour in the previous one to four weeks.
    2. Median of the same hour in the previous one to six days.
    3. Median of the observed values in the previous 168 hours.
    4. The most recent filled value.

    Observed values are preferred over previously imputed ones.
    """
    original = series.astype(float).to_numpy(copy=True)
    filled = original.copy()

    weekly_lags = range(HOURS_PER_WEEK, 5 * HOURS_PER_WEEK, HOURS_PER_WEEK)
    daily_lags = range(HOURS_PER_DAY, DAYS_PER_WEEK * HOURS_PER_DAY, HOURS_PER_DAY)

    for i in np.flatnonzero(np.isnan(original)):

        weekly_values = [
            original[i - lag]
            for lag in weekly_lags
            if i >= lag and np.isfinite(original[i - lag])
        ]
        if weekly_values:
            filled[i] = np.median(weekly_values)
            continue

        daily_values = [
            original[i - lag]
            for lag in daily_lags
            if i >= lag and np.isfinite(original[i - lag])
        ]
        if daily_values:
            filled[i] = np.median(daily_values)
            continue

        recent_values = original[max(0, i - HOURS_PER_WEEK):i]
        recent_values = recent_values[np.isfinite(recent_values)]
        if len(recent_values) > 0:
            filled[i] = np.median(recent_values)
            continue

        previous_values = filled[:i]
        previous_values = previous_values[np.isfinite(previous_values)]
        if len(previous_values) > 0:
            filled[i] = previous_values[-1]

    return pd.Series(filled, index=series.index, name=series.name)


def prepare_hourly_data(minute_data, target, min_coverage, test_steps):
    """
    Builds the hourly datasets used for modelling.

    Returns the observed hourly means, the modelling data with training gaps imputed,
    and a table of quality flags. The test period is never imputed.
    """
    hourly, quality = resample_hourly(minute_data, target)
    observed = hourly.copy()

    # Hours below the coverage threshold are treated as missing.
    unreliable = quality["coverage_pct"] < min_coverage
    clean = observed.copy()
    clean.loc[unreliable, :] = np.nan

    # Training gaps are filled from earlier observations.
    train = clean.iloc[:-test_steps].apply(historical_seasonal_imputation)
    test = clean.iloc[-test_steps:]
    processed = pd.concat([train, test]).sort_index().asfreq("h")

    quality = quality.copy()
    quality["below_threshold"] = unreliable
    quality["is_imputed"] = clean[target].isna() & processed[target].notna()
    quality["dataset_split"] = np.where(quality.index < test.index.min(), "train", "test")
    return observed, processed, quality
