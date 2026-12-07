# Household Power Consumption Forecasting

This project compares five simple benchmarks, SARIMAX, histogram gradient
boosting and Chronos-Bolt Tiny for forecasting household electricity demand
24 hours ahead.

## Dataset

The [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
contains minute readings from one household. Preprocessing combines `Date` and
`Time`, treats `?` as missing and drops partial hours at the dataset boundaries.
An hourly average needs at least 48 valid minute readings (80% coverage).
Training gaps are filled from earlier observations. Test metrics use observed
hours that meet the coverage threshold.

## Forecasting task

| Item | Definition |
|---|---|
| Target | `Global_active_power`, hourly mean (kW) |
| Horizon | 24 consecutive hours, issued daily at 21:00 on the dataset clock |
| Validation | 28 days immediately before the test period, used for model selection |
| Test | Final 14 days, with 14 forecast origins and 336 hourly targets |
| Metrics | MAE (primary), RMSE, MASE scaled by the training 24-hour seasonal naive error, and bias (forecast minus actual) |

All models use the same test forecast origins and observed targets. Later test
forecasts can use measurements from test hours that have already finished.
Calendar features are known ahead of time. SARIMAX uses calendar terms and
previous-day electrical measurements in its selected specification. The
feature model uses lagged target and electrical readings plus calendar terms.
Feature selection also evaluates rolling summaries. The electrical variables
are `Global_reactive_power`, `Voltage` and `Global_intensity`. Notebook 04 also
shows a conditional forecast using realised electrical readings for the target
hours. The main test comparison excludes that forecast.

## Installation

Run the commands from the repository root using Python 3.12. On Windows
PowerShell, create the environment and install the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use these commands on macOS or Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To use the environment without activating it, replace `python` in the commands
with `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS or Linux.

## Running the pipeline

```bash
python scripts/run_pipeline.py
```

The pipeline downloads missing data and the pinned Chronos checkpoint, prepares
the hourly data, fits or loads the configured models, and scores their test
forecasts. Runtime depends on the machine, first-run downloads and SARIMAX
optimisation. The pipeline uses the model settings in `src/household_power/config.py`.
The notebooks reproduce model selection and generate forecasts for the 24 hours
after the dataset ends.

The comparison can also run without Chronos.

```bash
python scripts/run_pipeline.py --skip-foundation
```

Both commands write to the same output files. A run that skips Chronos replaces
the saved comparison with one containing seven models.

| Pipeline output | Repository location |
|---|---|
| Observed values and model forecasts | [`all_forecasts.csv`](outputs/forecasts/all_forecasts.csv) |
| Accuracy metrics | [`model_comparison.csv`](outputs/metrics/model_comparison.csv) |
| SARIMAX fit status and attempts | [`sarimax_pipeline_fit.csv`](outputs/metrics/sarimax_pipeline_fit.csv) |
| Forecast and error plots | [`forecast_comparison.png`](outputs/figures/forecast_comparison.png), [`error_diagnostics.png`](outputs/figures/error_diagnostics.png) |

Console messages show the filenames. The links above give their locations in
the repository.

The pipeline and notebook 04 use the same final SARIMAX fitting function.
It starts from the default initial parameters, retries a non-converged fit once
from its fitted parameters, and requires convergence before forecasting.

## Notebooks

Run the notebooks in the order shown. The later notebooks read the processed
data and forecast files written by earlier notebooks.

| Notebook | Content |
|---|---|
| [01 · Data preparation](notebooks/01_data_download_and_cleaning.ipynb) | Download, missing values, hourly resampling and imputation |
| [02 · Exploratory analysis](notebooks/02_exploratory_analysis.ipynb) | Seasonality, ACF and PACF, decomposition and stationarity tests |
| [02b · Forecasting setup](notebooks/02b_forecasting_setup.ipynb) | Target, horizon, data windows and metrics |
| [03 · Benchmarks](notebooks/03_benchmark_models.ipynb) | Mean, naive, daily and weekly seasonal naive, and drift forecasts |
| [04 · SARIMAX](notebooks/04_sarimax_models.ipynb) | AIC order search, covariate comparison, residual diagnostics and 95% prediction intervals |
| [05 · Feature-based models](notebooks/05_feature_based_models.ipynb) | Feature group comparisons, gradient boosting tuning and permutation importance |
| [06 · Foundation model](notebooks/06_foundation_model.ipynb) | Zero-shot Chronos-Bolt Tiny forecasts on CPU with 80% prediction intervals |
| [07 · Model comparison](notebooks/07_model_comparison.ipynb) | Test metrics, forecast plots, error diagnostics and interval coverage |

Notebook 04 uses the saved SARIMAX search files in `outputs/metrics` when
available. It screens all 588 order combinations on eight weeks of history
before validation and refits the shortlist on the full history before
validation. Running the full search from scratch is substantially slower than
using the saved files. Notebook 06 downloads the Chronos checkpoint if it is
missing.

Notebook 05 exports feature group comparisons, tuning and permutation importance
tables to `outputs/metrics`. Notebook 07 combines the individual model outputs,
including the [24-hour forecast plots after the dataset ends](outputs/figures/next_24_hours_forecasts.png).

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests check forecast timing, feature availability, benchmark alignment,
metric calculations and the final SARIMAX convergence requirement.
The `.gitignore` file excludes the full `data/` folder, local model weights and
environment caches.

## Repository structure

```text
├── README.md
├── requirements.txt
├── data/                  raw and processed hourly data (ignored by Git)
├── notebooks/             analysis notebooks 01 to 07
├── outputs/               figures, forecasts and metrics
├── scripts/
│   ├── run_pipeline.py              pipeline entry point
│   ├── search_sarimax.py            SARIMAX order search (stage 1)
│   ├── refit_sarimax.py             SARIMAX shortlist refit (stage 2)
│   └── download_foundation_model.py Chronos checkpoint download
├── src/household_power/   reusable data, modelling, evaluation and plotting code
└── tests/                 forecast timing, scoring and SARIMAX fit checks
```
