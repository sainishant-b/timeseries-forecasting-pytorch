"""Tests for metrics, baselines, and end-to-end evaluation."""

from __future__ import annotations

import numpy as np

from forecast.evaluate import evaluate, naive_forecast, seasonal_naive_forecast
from forecast.metrics import all_metrics, mae, mape, rmse


def test_mae_rmse_zero_for_identical():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0


def test_mae_value():
    assert mae(np.array([0.0, 0.0]), np.array([1.0, 3.0])) == 2.0


def test_rmse_value():
    y, p = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert abs(rmse(y, p) - np.sqrt((9 + 16) / 2)) < 1e-9


def test_mape_basic():
    y, p = np.array([2.0, 4.0]), np.array([1.0, 4.0])
    # |(-1)/2| = 0.5 ; 0  => mean = 0.25 => 25%
    assert abs(mape(y, p) - 25.0) < 1e-6


def test_all_metrics_keys():
    rng = np.random.default_rng(0)
    m = all_metrics(rng.random(10), rng.random(10))
    assert set(m) == {"mae", "rmse", "mape"}


def test_naive_forecast():
    w = np.arange(10, dtype=float)
    np.testing.assert_array_equal(naive_forecast(w, 3), np.array([9, 9, 9]))


def test_seasonal_naive_forecast():
    w = np.arange(10, dtype=float)  # last season (size 4) = [6,7,8,9]
    out = seasonal_naive_forecast(w, horizon=5, season=4)
    np.testing.assert_array_equal(out, np.array([6, 7, 8, 9, 6]))


def test_evaluate_runs_and_writes_plot(tiny_settings, trained_bundle):
    results, plot_path = evaluate(tiny_settings, bundle=trained_bundle)
    for key in ("model", "naive", "seasonal_naive"):
        assert set(results[key]) == {"mae", "rmse", "mape"}
    assert results["n_test_windows"] > 0
    assert plot_path is not None and plot_path.exists()
