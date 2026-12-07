"""
tests/test_metrics.py

Offline synthetic unit tests for Step 2.2-S4 forecasting and trading metrics.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from src.forecasting.metrics import (
    bootstrap_ci,
    directional_accuracy,
    mae,
    net_returns_after_costs,
    rmse,
    sharpe_annualised,
    up_class_metrics,
)


def test_hand_computed_accuracy_mae_rmse_and_confusion():
    y_true = np.array([1.0, -2.0, 3.0, -1.0])
    y_pred = np.array([2.0, 1.0, 1.0, -3.0])

    # Directions: (+,+)=hit, (-,+)=miss, (+,+)=hit, (-,-)=hit -> 3/4 = 0.75
    assert directional_accuracy(y_true, y_pred) == 0.75

    # Errors: |1-2|=1, |-2-1|=3, |3-1|=2, |-1-(-3)|=2 -> MAE = 8/4 = 2.0
    assert mae(y_true, y_pred) == 2.0

    # Squared errors: 1 + 9 + 4 + 4 = 18 -> RMSE = sqrt(4.5)
    assert np.isclose(rmse(y_true, y_pred), np.sqrt(4.5))

    # Up class (>0): true=[T, F, T, F], pred=[T, T, T, F] -> TP=2, FP=1, FN=0, TN=1
    cls = up_class_metrics(y_true, y_pred)
    assert cls["tp"] == 2
    assert cls["fp"] == 1
    assert cls["fn"] == 0
    assert cls["tn"] == 1
    assert np.isclose(cls["precision"], 2.0 / 3.0)
    assert cls["recall"] == 1.0
    assert cls["confusion_matrix"] == [[1, 1], [0, 2]]


def test_sharpe_annualised_and_net_returns_after_costs():
    # Constant zero-volatility returns -> 0.0
    assert sharpe_annualised([0.001, 0.001, 0.001, 0.001]) == 0.0

    # Hand-computed Sharpe with risk_free_annual=0.0: [0.01, 0.03] -> mean=0.02, std=sqrt(2e-4)
    rets = np.array([0.01, 0.03])
    expected_sharpe = (0.02 / np.std(rets, ddof=1)) * np.sqrt(252)
    assert np.isclose(sharpe_annualised(rets, risk_free_annual=0.0, trading_days=252), expected_sharpe)

    # Transaction costs (10 bps = 0.001 per side):
    # Day 0: 0 -> +1 (1 side, cost 0.001)
    # Day 1: +1 -> +1 (0 sides, cost 0)
    # Day 2: +1 -> -1 (2 sides, cost 0.002)
    # Day 3: -1 -> 0  (1 side, cost 0.001)
    pos = [1.0, 1.0, -1.0, 0.0]
    raw_ret = [0.01, 0.02, -0.01, 0.05]
    net = net_returns_after_costs(pos, raw_ret, cost_bps=10.0)
    assert np.allclose(net, [0.009, 0.020, 0.008, -0.001])


def test_bootstrap_ci_fair_coin_contains_half_and_date_clustering_is_wider():
    rng = np.random.default_rng(42)
    n_days = 400
    n_stocks = 30
    base = date(2022, 1, 3)

    dates = []
    values = []
    for d_idx in range(n_days):
        d = base + timedelta(days=d_idx)
        # Same-day regime induces cross-sectional correlation across stocks, fair overall (p=0.5)
        day_p = 0.8 if rng.random() < 0.5 else 0.2
        day_draws = (rng.random(n_stocks) < day_p).astype(float)
        dates.extend([d] * n_stocks)
        values.extend(day_draws.tolist())

    est, low_date, high_date = bootstrap_ci(dates, values, n_boot=1000, seed=42, by_date=True)
    _, low_row, high_row = bootstrap_ci(dates, values, n_boot=1000, seed=42, by_date=False)

    assert low_date <= 0.5 <= high_date
    assert low_date <= est <= high_date
    # Date-clustered CI must be substantially wider than naive row-level CI
    assert (high_date - low_date) > 2.0 * (high_row - low_row)
