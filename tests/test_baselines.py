"""
tests/test_baselines.py

Offline unit tests using synthetic series for Step 2.2-S2 ADF stationarity
checks and baseline forecasting metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting.baselines import (
    close_mae,
    directional_accuracy,
    evaluate_arima_walk_forward,
    evaluate_naive_baselines,
)
from src.forecasting.eda_timeseries import prepare_price_and_returns, run_adf_test


def test_random_walk_has_high_adf_pvalue_and_returns_have_low_pvalue():
    rng = np.random.default_rng(42)
    n = 1000
    log_returns = rng.normal(loc=0.0003, scale=0.015, size=n)
    prices = 100.0 * np.exp(np.cumsum(log_returns))

    price_adf = run_adf_test(pd.Series(prices))
    return_adf = run_adf_test(pd.Series(log_returns))

    assert price_adf["p_value"] > 0.05
    assert return_adf["p_value"] < 0.01


def test_naive_baselines_on_synthetic_rising_series():
    dates = pd.bdate_range("2021-12-29", periods=10, tz="Asia/Kolkata")
    closes = [100.0, 102.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0]
    raw = pd.DataFrame(
        {
            "timestamp": dates.tz_convert("UTC"),
            "close": closes,
        }
    )
    prepared = prepare_price_and_returns(raw)

    results = evaluate_naive_baselines(
        prepared,
        test_start="2022-01-01",
        test_end="2024-12-31",
    )
    by_model = {r["model"]: r for r in results}

    assert set(by_model.keys()) == {"always_up", "persistence", "random_walk"}
    assert by_model["always_up"]["n_days"] == 7
    assert by_model["always_up"]["directional_accuracy"] == 1.0
    assert by_model["persistence"]["directional_accuracy"] == 1.0
    assert by_model["random_walk"]["close_mae"] == 1.0


def test_arima_walk_forward_runs_offline_on_synthetic_series():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2021-06-01", periods=200, tz="Asia/Kolkata")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=200)))
    prepared = prepare_price_and_returns(
        pd.DataFrame({"timestamp": dates.tz_convert("UTC"), "close": prices})
    )

    res = evaluate_arima_walk_forward(
        prepared,
        order=(1, 0, 1),
        target_mode="returns",
        test_start="2022-01-01",
        test_end="2022-03-01",
        train_window_days=100,
        retrain_every_days=20,
    )
    assert res["model"] == "ARIMA(1, 0, 1) (returns)"
    assert res["n_days"] > 0
    assert 0.0 <= res["directional_accuracy"] <= 1.0
    assert res["close_mae"] > 0.0


def test_metric_helpers():
    assert directional_accuracy(np.array([1, 0, 1, 1]), np.array([1, 1, 1, 0])) == 0.5
    assert close_mae(np.array([100.0, 105.0]), np.array([102.0, 101.0])) == 3.0
