"""SARIMAX order search, fitting and rolling forecasts with a daily seasonal period."""

from itertools import product
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from ..config import HORIZON, HOURS_PER_DAY, METRIC_DIR, SARIMAX_MAXITER
from ..evaluation import forecast_schedule


ORDER_COLUMNS = ("p", "d", "q", "P", "D", "Q", "period")
# Daily seasonal configurations (P, D, Q, period) searched for every non-seasonal order.
SEASONAL_ORDERS = (
    (0, 0, 0, HOURS_PER_DAY),
    (1, 0, 0, HOURS_PER_DAY),
    (0, 0, 1, HOURS_PER_DAY),
    (0, 1, 1, HOURS_PER_DAY),
)
# Hours left out of every likelihood, equal to the most hours any order loses to differencing.
COMMON_BURN = HOURS_PER_DAY + 2


def candidate_orders():
    """Returns every pair of (p, d, q) and seasonal order: 7 x 3 x 7 x 4 = 588 candidates."""
    return product(product(range(7), range(3), range(7)), SEASONAL_ORDERS)


def grid_output_path(hours, maxiter):
    """Identifies the saved screen by its training window and iteration limit."""
    return METRIC_DIR / (
        f"sarimax_grid_{hours[0]:%Y%m%dT%H}_{hours[-1]:%Y%m%dT%H}_iter{maxiter}.csv"
    )


def fit_grid_candidate(series, order, seasonal_order, maxiter, start=None, exog=None):
    """Fits one order and returns a record with its AIC, convergence status and parameters."""
    started_at = perf_counter()
    record = dict(zip(ORDER_COLUMNS, order + seasonal_order))
    record.update(
        status="failed", aic=None, iterations=None, likelihood_hours=None, parameters="", warnings="", error=""
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            lost_hours = order[1] + HOURS_PER_DAY * seasonal_order[1]
            has_terms = (
                lost_hours == 0 or exog is not None
                or any((order[0], order[2], seasonal_order[0], seasonal_order[2]))
            )
            # The adjusted burn-in aligns the likelihood windows across orders.
            model = SARIMAX(
                series,
                exog=exog,
                order=order,
                seasonal_order=seasonal_order,
                trend="c" if lost_hours == 0 else "n",
                simple_differencing=True,
                loglikelihood_burn=COMMON_BURN - lost_hours,
                concentrate_scale=has_terms,
            )
            initial = None
            if start is not None:
                initial = [start.get(name, 0.0 if name != "sigma2" else 1.0) for name in model.param_names]
            fit = model.fit(
                start_params=initial, disp=False, maxiter=maxiter, low_memory=True, cov_type="none",
            )
            if not np.isfinite(fit.aic):
                raise ValueError("The fit did not return a finite AIC.")
            parameters = fit.params.to_dict()
            if model.concentrate_scale:
                parameters["sigma2"] = float(fit.scale)
            record.update(
                status="converged" if fit.mle_retvals["converged"] else "not_converged",
                aic=float(fit.aic),
                iterations=fit.mle_retvals.get("iterations"),
                likelihood_hours=fit.nobs_effective,
                parameters=json.dumps(parameters),
            )
        except (ValueError, RuntimeError, OverflowError, FloatingPointError, np.linalg.LinAlgError) as error:
            record["error"] = f"{type(error).__name__}: {error}"
        record["warnings"] = " | ".join(
            dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught)
        )
    record["seconds"] = perf_counter() - started_at
    return record


def fit_final_sarimax(series, order, seasonal_order, exog=None):
    """Fits the final model from shared initial settings and requires convergence."""
    attempts = []
    start = None
    with threadpool_limits(limits=1, user_api="blas"):
        for attempt in (1, 2):
            record = fit_grid_candidate(
                series, order, seasonal_order, SARIMAX_MAXITER, start=start, exog=exog,
            )
            attempts.append(dict(record, attempt=attempt, hours=len(series)))
            if record["status"] == "converged" and record["parameters"]:
                return record, attempts
            if record["status"] != "not_converged" or not record["parameters"]:
                break
            # The second attempt continues from the first attempt's parameters.
            start = json.loads(record["parameters"])
    raise RuntimeError(
        f"The final SARIMAX fit did not converge after {len(attempts)} attempt(s). "
        f"Status: {record['status']}. {record['error']}"
    )


def filter_levels(series, order, seasonal_order, parameters, exog=None):
    """Applies fitted coefficients to a model in levels (kW) and returns it with its one-step residuals."""
    # The series is filtered in chunks to limit memory use.
    chunk_size = 4096
    first = series.iloc[:chunk_size]
    model = SARIMAX(
        first, exog=exog.loc[first.index] if exog is not None else None,
        order=order, seasonal_order=seasonal_order,
        trend="c" if order[1] + seasonal_order[1] == 0 else "n",
        loglikelihood_burn=COMMON_BURN,
    )
    fit = model.filter([parameters[name] for name in model.param_names], cov_type="none")
    residuals = [fit.resid]
    for start in range(chunk_size, len(series), chunk_size):
        block = series.iloc[start:start + chunk_size]
        fit = fit.extend(
            block, exog=exog.loc[block.index] if exog is not None else None, loglikelihood_burn=0,
        )
        residuals.append(fit.resid)
    return fit, pd.concat(residuals)


def forecast_levels(fit, horizon=HORIZON, exog=None):
    """Returns point forecasts and 95% prediction intervals in kW."""
    if fit.model.simple_differencing:
        raise ValueError("Use a levels model to forecast power in kW.")
    forecast = fit.get_forecast(steps=horizon, exog=exog)
    bounds = forecast.conf_int(alpha=0.05)
    return pd.DataFrame({
        "sarimax": forecast.predicted_mean,
        "lower_95": bounds.iloc[:, 0],
        "upper_95": bounds.iloc[:, 1],
    }).rename_axis("target_hour")


def rolling_sarimax(fit, completed_hours, horizon=HORIZON, exog=None):
    """Returns rolling forecasts from fixed coefficients, updating the state after each completed block."""
    schedule = forecast_schedule(completed_hours.index, horizon)
    blocks = []
    for origin in schedule["origin"].unique():
        hours = schedule.index[schedule["origin"].eq(origin)]
        regressors = exog.loc[hours] if exog is not None else None
        block = forecast_levels(fit, horizon, exog=regressors)
        if not block.index.equals(hours):
            raise ValueError(f"SARIMAX forecast is misaligned at {origin}.")
        blocks.append(block)
        fit = fit.extend(completed_hours.loc[hours], exog=regressors, loglikelihood_burn=0)
    return schedule.join(pd.concat(blocks))
