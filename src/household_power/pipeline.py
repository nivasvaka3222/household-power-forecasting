"""
End-to-end forecasting pipeline.

Steps:
    1. Download or load the dataset and prepare the hourly data.
    2. Split the data into training and test periods.
    3. Forecast the test period with the benchmark models.
    4. Forecast with the SARIMAX model.
    5. Forecast with the feature-based model.
    6. Forecast with the foundation model.
    7. Evaluate all forecasts and save forecasts, metrics and figures.

The model settings were selected on validation data in the notebooks and are fixed in config.py.
Every model issues one 24-hour forecast per day over the 14-day test period.
"""

import json
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .data import download_dataset, load_raw_data, parse_timestamps, prepare_hourly_data
from .evaluation import daily_mase_scale, forecast_schedule, score_forecasts
from .features import (
    FEATURE_GROUPS, direct_features, previous_day_measurements, standardised_measurements,
    weekend_calendar_features,
)
from .models.benchmarks import BENCHMARK_COLUMNS, rolling_benchmarks
from .models.feature_models import fit_hist_gradient_boosting
from .models.sarimax import filter_levels, fit_final_sarimax, rolling_sarimax
from .plotting import BLUE, apply_plot_style, format_dates


MODEL_LABELS = {
    "mean": "Mean",
    "naive": "Naive",
    "seasonal_naive_daily": "Daily seasonal naive",
    "seasonal_naive_weekly": "Weekly seasonal naive",
    "drift": "Drift",
    "sarimax": "SARIMAX",
    "feature_model": "Feature model (gradient boosting)",
    "foundation_model": "Foundation model (Chronos-Bolt Tiny)",
}


# ------------------------------------------------------------
# 1. Data loading and preparation
# ------------------------------------------------------------

def prepare_data():
    """Downloads the dataset if needed, prepares the hourly data and saves the processed files."""
    for folder in (config.RAW_DIR, config.PROCESSED_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    if not config.DATA_PATH.exists():
        print("Downloading the dataset from UCI...")
        download_dataset(config.DATA_URL, config.ZIP_PATH, config.DATA_PATH)

    minute_data = parse_timestamps(load_raw_data(config.DATA_PATH))
    observed, processed, quality = prepare_hourly_data(
        minute_data, config.TARGET, config.MIN_COVERAGE, config.TEST_HOURS
    )

    observed.to_csv(config.HOURLY_OBSERVED_PATH, index_label="datetime")
    processed.to_csv(config.HOURLY_MODEL_PATH, index_label="datetime")
    quality.to_csv(config.HOURLY_QUALITY_PATH, index_label="datetime")

    # The saved files are read back, so the models use exactly the data the notebooks load.
    return tuple(
        pd.read_csv(path, index_col="datetime", parse_dates=True).asfreq("h")
        for path in (
            config.HOURLY_OBSERVED_PATH,
            config.HOURLY_MODEL_PATH,
            config.HOURLY_QUALITY_PATH,
        )
    )


# ------------------------------------------------------------
# 2. Train/test split
# ------------------------------------------------------------

def split_data(observed, quality):
    """Returns the reliable observed target for the training and test periods."""
    actual = observed[config.TARGET].mask(quality["below_threshold"])
    train_actual = actual.loc[quality["dataset_split"].eq("train")]
    test_actual = actual.loc[quality["dataset_split"].eq("test")]
    return train_actual, test_actual


# ------------------------------------------------------------
# 3. Benchmark models
# ------------------------------------------------------------

def forecast_benchmarks(history, test_hours):
    """Returns rolling 24-hour forecasts of the five benchmark models."""
    return rolling_benchmarks(history, test_hours, config.HORIZON)[list(BENCHMARK_COLUMNS)]


# ------------------------------------------------------------
# 4. SARIMAX model
# ------------------------------------------------------------

def forecast_sarimax(processed, train_hours, test_hours):
    """Fits the selected SARIMAX model on the training period and returns rolling test forecasts."""
    target = processed[config.TARGET].asfreq("h")
    train, test = target.loc[train_hours], target.loc[test_hours]

    # Regressors: weekend calendar terms and electrical measurements from the previous day.
    # The measurements are standardised with pre-validation statistics, as in the notebooks.
    reference_hours = train_hours[:-config.VALIDATION_HOURS]
    measured = standardised_measurements(processed[config.MEASURED].asfreq("h"), reference_hours)
    regressors = weekend_calendar_features(target.index).join(
        previous_day_measurements(measured, target.index)
    )

    record, attempts = fit_final_sarimax(
        train, config.SARIMAX_ORDER, config.SARIMAX_SEASONAL_ORDER,
        exog=regressors.loc[train_hours],
    )
    # The fit log stores each optimisation attempt used by the pipeline.
    pd.DataFrame(attempts).to_csv(config.METRIC_DIR / "sarimax_pipeline_fit.csv", index=False)
    print(f"   fit status: {record['status']} | AIC {record['aic']:.1f} | {record['seconds']:.0f} s")

    # Fitted coefficients are transferred to a model in levels to forecast in kW.
    model, _ = filter_levels(
        train, config.SARIMAX_ORDER, config.SARIMAX_SEASONAL_ORDER,
        json.loads(record["parameters"]), exog=regressors.loc[train_hours],
    )
    return rolling_sarimax(model, test, config.HORIZON, exog=regressors)["sarimax"]


# ------------------------------------------------------------
# 5. Feature-based model
# ------------------------------------------------------------

def forecast_feature_model(processed, train_actual, test_hours):
    """Fits the selected gradient boosting model and returns direct 24-hour test forecasts."""
    data = processed[[config.TARGET, *config.MEASURED]]
    history = data.loc[train_actual.index]
    columns = [name for group in config.FEATURE_MODEL_GROUPS for name in FEATURE_GROUPS[group]]

    # Training rows start at the first forecast origin with a full week of earlier history.
    ready_hours = history.index[config.HOURS_PER_WEEK:]
    first_origin = ready_hours[ready_hours.hour == test_hours[0].hour][0]
    fit_schedule = forecast_schedule(
        pd.date_range(first_origin, history.index[-1], freq="h"), config.HORIZON
    )
    model = fit_hist_gradient_boosting(
        direct_features(history, fit_schedule)[columns],
        train_actual.reindex(fit_schedule.index),
        config.FEATURE_MODEL_MAX_LEAVES,
    )

    # Features use only hours completed before each forecast origin.
    test_schedule = forecast_schedule(test_hours, config.HORIZON)
    test_features = direct_features(data, test_schedule)[columns]
    return pd.Series(model.predict(test_features), index=test_hours, name="feature_model")


# ------------------------------------------------------------
# 6. Foundation model
# ------------------------------------------------------------

def forecast_foundation_model(history, test_hours):
    """Returns zero-shot Chronos-Bolt median forecasts for the test period."""
    from transformers.utils import logging as transformers_logging

    from .models.foundation import load_chronos, model_directory, rolling_chronos

    # The weight-loading progress bar is switched off to keep the console output readable.
    transformers_logging.disable_progress_bar()

    # The pinned checkpoint is downloaded once and verified against its checksum.
    checkpoint = model_directory(config.ROOT)
    if not all((checkpoint / name).is_file() for name in ("config.json", "model.safetensors")):
        subprocess.run(
            [sys.executable, str(config.SCRIPT_DIR / "download_foundation_model.py")], check=True
        )

    pipeline = load_chronos(config.ROOT)
    return rolling_chronos(pipeline, history, test_hours, config.HORIZON)["foundation"]


# ------------------------------------------------------------
# 7. Evaluation and plotting
# ------------------------------------------------------------

def evaluate_forecasts(test_actual, forecasts, train_actual):
    """Scores every model with MAE, RMSE, MASE and Bias on the same test hours."""
    scores = score_forecasts(test_actual, forecasts, daily_mase_scale(train_actual))
    return scores[["MAE", "RMSE", "MASE", "Bias"]].sort_values("MASE").reset_index()


def plot_forecasts(test_actual, forecasts, metrics):
    """Plots the observed test series against each model's forecasts."""
    order = metrics["model"].tolist()
    mae = metrics.set_index("model")["MAE"]

    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, order):
        ax.plot(test_actual.index, test_actual, color="black", linewidth=1.0, label="Observed")
        ax.plot(forecasts.index, forecasts[name], color=BLUE, linewidth=1.2, label="Forecast")
        ax.set_title(f"{MODEL_LABELS[name]} (MAE {mae[name]:.3f} kW)", loc="left", fontsize=10)
        format_dates(ax)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper left", ncols=2, fontsize=8)
    fig.suptitle(f"Household Power Forecasts over the {config.TEST_DAYS}-day Test Period", fontweight="bold")
    fig.supxlabel("Target hour")
    fig.supylabel("Global active power (kW)")
    return fig


def plot_error_diagnostics(test_actual, forecasts, metrics):
    """Plots the signed errors of each model and the mean absolute error by forecast lead."""
    order = metrics["model"].tolist()
    errors = forecasts[order].sub(test_actual, axis=0).dropna()
    leads = forecast_schedule(forecasts.index, config.HORIZON)["lead_hours"]
    by_lead = errors.abs().groupby(leads.loc[errors.index]).mean()

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    left.boxplot(
        [errors[name] for name in reversed(order)],
        orientation="horizontal",
        tick_labels=[MODEL_LABELS[name] for name in reversed(order)],
        flierprops={"markersize": 2.5, "markeredgecolor": "0.4"},
    )
    left.axvline(0, color="0.45", linestyle=":")
    left.set(title="Signed Errors on the Test Hours", xlabel="Forecast minus actual (kW)")

    for name in order:
        if name not in {"mean", "naive", "drift"}:
            right.plot(by_lead.index, by_lead[name], linewidth=1.4, label=MODEL_LABELS[name])
    right.set(
        title="MAE by Forecast Lead",
        xlabel="Lead (hours)",
        ylabel="MAE (kW)",
        xticks=[1, 4, 8, 12, 16, 20, 24],
    )
    right.legend(fontsize=8)
    return fig


# ------------------------------------------------------------
# 8. Main pipeline
# ------------------------------------------------------------

def run_pipeline(include_foundation=True):
    """Runs every step and saves the forecasts, the metrics and the figures."""
    for folder in (config.FORECAST_DIR, config.METRIC_DIR, config.FIGURE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    apply_plot_style()

    print("1. Preparing the data")
    observed, processed, quality = prepare_data()
    train_actual, test_actual = split_data(observed, quality)
    train_hours, test_hours = train_actual.index, test_actual.index
    history = processed[config.TARGET]
    print(f"   training: {train_hours[0]} to {train_hours[-1]} ({len(train_hours):,} hours)")
    print(f"   test:     {test_hours[0]} to {test_hours[-1]} ({len(test_hours):,} hours)")

    print("2. Benchmark models")
    forecasts = forecast_benchmarks(history, test_hours)

    print("3. SARIMAX model")
    forecasts["sarimax"] = forecast_sarimax(processed, train_hours, test_hours)

    print("4. Feature-based model")
    forecasts["feature_model"] = forecast_feature_model(processed, train_actual, test_hours)

    if include_foundation:
        print("5. Foundation model")
        forecasts["foundation_model"] = forecast_foundation_model(history, test_hours)

    print("6. Evaluation")
    metrics = evaluate_forecasts(test_actual, forecasts, train_actual)
    print(metrics.assign(model=metrics["model"].map(MODEL_LABELS)).round(4).to_string(index=False))

    # Outputs.
    forecast_path = config.FORECAST_DIR / "all_forecasts.csv"
    metric_path = config.METRIC_DIR / "model_comparison.csv"
    figure_paths = {
        config.FIGURE_DIR / "forecast_comparison.png": plot_forecasts(test_actual, forecasts, metrics),
        config.FIGURE_DIR / "error_diagnostics.png": plot_error_diagnostics(test_actual, forecasts, metrics),
    }

    forecasts.assign(actual=test_actual)[["actual", *forecasts.columns]].to_csv(
        forecast_path, index_label="datetime"
    )
    metrics.to_csv(metric_path, index=False)
    for path, fig in figure_paths.items():
        fig.savefig(path)
        plt.close(fig)

    print("Saved outputs:")
    for path in (forecast_path, metric_path, *figure_paths):
        print("  ", path.name)
    return metrics, forecasts
