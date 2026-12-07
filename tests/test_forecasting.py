"""Checks forecast timing, accuracy metrics and final-model convergence."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power.comparison import add_aligned_forecasts
from household_power.config import MEASURED, TARGET
from household_power.evaluation import daily_mase_scale, forecast_schedule, score_forecasts
from household_power.features import direct_features, previous_day_measurements
from household_power.models.benchmarks import benchmark_forecasts, rolling_benchmarks
from household_power.models.sarimax import fit_final_sarimax


class ForecastTimingTests(unittest.TestCase):
    def setUp(self):
        hours = pd.date_range("2020-01-01", periods=240, freq="h")
        self.history = pd.DataFrame(
            {name: np.arange(240, dtype=float) + offset
             for offset, name in enumerate([TARGET, *MEASURED])}, index=hours,
        )
        self.hours = hours[-48:]

    def test_direct_features_ignore_values_from_the_origin_onward(self):
        for origin in self.hours[::24]:
            schedule = forecast_schedule(pd.date_range(origin, periods=24, freq="h"))
            expected = direct_features(self.history, schedule)
            changed = self.history.copy()
            changed.loc[origin:, :] = -999.0
            pd.testing.assert_frame_equal(expected, direct_features(changed, schedule))

    def test_features_use_the_last_completed_hour_and_previous_day(self):
        schedule = forecast_schedule(self.hours)
        features = direct_features(self.history, schedule)
        for target_hour, row in schedule.iterrows():
            origin = row["origin"]
            self.assertEqual(features.loc[target_hour, "power_origin_lag_1"],
                             self.history.loc[origin - pd.Timedelta(hours=1), TARGET])
            self.assertEqual(features.loc[target_hour, "power_target_lag_24"],
                             self.history.loc[target_hour - pd.Timedelta(hours=24), TARGET])

    def test_sarimax_regressors_ignore_future_measurements(self):
        measured = self.history[MEASURED]
        expected = previous_day_measurements(measured, measured.index).loc[self.hours[:24]]
        changed = measured.copy()
        changed.loc[self.hours[0]:, :] = -999.0
        actual = previous_day_measurements(changed, changed.index).loc[self.hours[:24]]
        pd.testing.assert_frame_equal(expected, actual)

    def test_benchmarks_use_only_completed_blocks(self):
        series = self.history[TARGET]
        output = rolling_benchmarks(series, self.hours)
        for origin in self.hours[::24]:
            changed = series.copy()
            changed.loc[origin:] = -999.0
            block_hours = pd.date_range(origin, periods=24, freq="h", name="target_hour")
            block = rolling_benchmarks(changed, block_hours)
            pd.testing.assert_frame_equal(output.loc[block_hours], block, check_freq=False)

    def test_seasonal_benchmarks_select_the_correct_day(self):
        series = self.history[TARGET].iloc[:192]
        forecast = benchmark_forecasts(series)
        np.testing.assert_array_equal(forecast.seasonal_naive_daily, series.iloc[-24:])
        np.testing.assert_array_equal(forecast.seasonal_naive_weekly, series.iloc[-168:-144])

    def test_alignment_rejects_different_origins(self):
        base = forecast_schedule(self.hours)
        other = base.assign(prediction=1.0)
        other["origin"] += pd.Timedelta(hours=1)
        with self.assertRaises(AssertionError):
            add_aligned_forecasts(base, other, {"prediction": "prediction"})

    def test_schedule_rejects_missing_hours(self):
        with self.assertRaises(ValueError):
            forecast_schedule(self.hours.delete(12))


class MetricTests(unittest.TestCase):
    def test_scores_match_hand_calculation(self):
        actual = pd.Series([1.0, 3.0, np.nan])
        forecasts = pd.DataFrame({"model": [2.0, 1.0, np.nan]})
        score = score_forecasts(actual, forecasts, scale=2).loc["model"]
        self.assertAlmostEqual(score.MAE, 1.5)
        self.assertAlmostEqual(score.RMSE, np.sqrt(2.5))
        self.assertAlmostEqual(score.MASE, 0.75)
        self.assertAlmostEqual(score.Bias, -0.5)
        self.assertEqual(score.Scored_hours, 2)

    def test_mase_uses_reliable_daily_training_pairs(self):
        history = pd.Series(np.arange(72, dtype=float),
                            index=pd.date_range("2020-01-01", periods=72, freq="h"))
        history.iloc[30] = np.nan
        self.assertEqual(daily_mase_scale(history), 24.0)

    def test_missing_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            score_forecasts(pd.Series([1.0, 2.0]), pd.DataFrame({"model": [1.0, np.nan]}), 1)


class FinalFitTests(unittest.TestCase):
    def record(self, status):
        return {"status": status, "parameters": json.dumps({"ar.L1": 0.5}), "error": ""}

    @patch("household_power.models.sarimax.fit_grid_candidate")
    def test_final_fit_retries_from_previous_parameters(self, fitter):
        fitter.side_effect = [self.record("not_converged"), self.record("converged")]
        record, attempts = fit_final_sarimax(pd.Series([1.0, 2.0]), (1, 0, 0), (0, 0, 0, 24))
        self.assertEqual(record["status"], "converged")
        self.assertEqual(len(attempts), 2)
        self.assertIsNone(fitter.call_args_list[0].kwargs["start"])
        self.assertEqual(fitter.call_args_list[1].kwargs["start"], {"ar.L1": 0.5})

    @patch("household_power.models.sarimax.fit_grid_candidate")
    def test_unconverged_parameters_cannot_be_used_for_forecasts(self, fitter):
        fitter.return_value = self.record("not_converged")
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            fit_final_sarimax(pd.Series([1.0, 2.0]), (1, 0, 0), (0, 0, 0, 24))
        self.assertEqual(fitter.call_count, 2)


if __name__ == "__main__":
    unittest.main()
