"""Project paths, forecasting settings and the model settings selected in the notebooks."""

from pathlib import Path


# Project directories.
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FORECAST_DIR = ROOT / "outputs" / "forecasts"
METRIC_DIR = ROOT / "outputs" / "metrics"
FIGURE_DIR = ROOT / "outputs" / "figures"
SCRIPT_DIR = ROOT / "scripts"

# Dataset source and local files.
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
ZIP_PATH = RAW_DIR / "household_power_consumption.zip"
DATA_PATH = RAW_DIR / "household_power_consumption.txt"
HOURLY_OBSERVED_PATH = PROCESSED_DIR / "household_power_hourly_observed.csv"
HOURLY_MODEL_PATH = PROCESSED_DIR / "household_power_hourly.csv"
HOURLY_QUALITY_PATH = PROCESSED_DIR / "hourly_data_quality.csv"

# Variables.
TARGET = "Global_active_power"
MEASURED = ["Global_reactive_power", "Voltage", "Global_intensity"]

# Forecasting problem.
MINUTES_PER_HOUR = 60
HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
HOURS_PER_WEEK = DAYS_PER_WEEK * HOURS_PER_DAY
HORIZON = HOURS_PER_DAY
TEST_DAYS = 14
VALIDATION_DAYS = 28
TEST_HOURS = TEST_DAYS * HOURS_PER_DAY
VALIDATION_HOURS = VALIDATION_DAYS * HOURS_PER_DAY
MIN_COVERAGE = 80  # Minimum percentage of valid minutes per hour.

# SARIMAX settings selected by AIC and validation MAE in notebook 04.
SARIMAX_ORDER = (1, 0, 5)
SARIMAX_SEASONAL_ORDER = (0, 1, 1, HOURS_PER_DAY)
SARIMAX_MAXITER = 200
SARIMAX_SEARCH_WEEKS = 8
SARIMAX_SEARCH_MAXITER = 50
SARIMAX_REFIT_MAXITER = 80
SARIMAX_SHORTLIST_PATH = METRIC_DIR / "sarimax_shortlist.csv"

# Gradient boosting settings selected by validation MAE in notebook 05.
FEATURE_MODEL_GROUPS = ("lags", "calendar", "electrical")
FEATURE_MODEL_MAX_LEAVES = 31
FEATURE_MODEL_LEAF_GRID = (7, 15, 31)
