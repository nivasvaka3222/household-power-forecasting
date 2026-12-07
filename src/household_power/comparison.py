"""Helpers for combining and comparing the forecasts of all models."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def add_aligned_forecasts(base, other, columns):
    """Joins model forecasts after checking that origins, leads and actuals match."""
    if not base.index.is_unique or not base.index.equals(other.index):
        raise ValueError("Forecast tables must have identical, unique target hours.")
    keys = ["origin", "lead_hours"]
    pd.testing.assert_frame_equal(base[keys], other[keys], check_freq=False)
    if ("actual" in base) != ("actual" in other):
        raise ValueError("Both tables must have actuals, or both must omit them.")
    if "actual" in base:
        np.testing.assert_allclose(base["actual"], other["actual"], rtol=1e-14, atol=0, equal_nan=True)
    return base.join(other[list(columns)].rename(columns=columns))


def normal_80_from_95(center, lower, upper):
    """Rescales a symmetric 95% normal interval to the 80% level."""
    half_width = (upper - lower) / 2
    if not np.isfinite(half_width).all() or not half_width.gt(0).all():
        raise ValueError("The original interval must have a finite positive width.")
    np.testing.assert_allclose((lower + upper) / 2, center, rtol=1e-12, atol=1e-12)
    width_80 = half_width * norm.ppf(0.90) / norm.ppf(0.975)
    return center - width_80, center + width_80
