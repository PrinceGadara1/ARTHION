"""
tests/test_signal_model_eval.py

Offline synthetic unit tests for Step 2.3-S4 LightGBM wrapper and evaluation metrics.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.signals.evaluate_signal import (
    baseline_always_hold_proba,
    baseline_prior_random,
    baseline_trend_rule_proba,
    evaluate_predictions,
    mean_fwd_ret_by_predicted_class,
)
from src.signals.lgbm_model import fit_lgbm, predict_proba


def _make_separable_data(n: int = 300, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "f0": rng.normal(0.0, 1.0, size=n),
            "f1": rng.normal(0.0, 1.0, size=n),
            "f_nan": np.where(rng.random(n) < 0.7, np.nan, rng.normal(0.0, 1.0, size=n)),
            "f_all_nan": np.full(n, np.nan),
        }
    )
    y = np.where(X["f0"] > 0.6, 2, np.where(X["f0"] < -0.6, 0, 1))
    return X, y


def test_lgbm_proba_sum_order_and_nan_passthrough() -> None:
    X_train, y_train = _make_separable_data(n=360, seed=7)
    model = fit_lgbm(
        X_train,
        y_train,
        params={"n_estimators": 40, "min_child_samples": 10, "num_leaves": 7},
        class_weight="balanced",
        seed=42,
    )

    X_probe = pd.DataFrame(
        {
            "f0": [-2.5, 0.0, 2.5],
            "f1": [0.1, -0.2, 0.3],
            "f_nan": [np.nan, 1.0, np.nan],
            "f_all_nan": [np.nan, np.nan, np.nan],
        }
    )
    proba = predict_proba(model, X_probe)

    assert proba.shape == (3, 3)
    assert np.all(np.isfinite(proba))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    # Strict class order [0=SELL, 1=HOLD, 2=BUY].
    assert np.argmax(proba, axis=1).tolist() == [0, 1, 2]


def test_evaluate_predictions_known_case_and_date_averaged_returns() -> None:
    y_true = np.array([0, 1, 2, 2])
    proba = np.array(
        [
            [0.8, 0.1, 0.1],  # pred 0 (correct)
            [0.1, 0.8, 0.1],  # pred 1 (correct)
            [0.1, 0.1, 0.8],  # pred 2 (correct)
            [0.1, 0.6, 0.3],  # pred 1 (wrong; true 2)
        ]
    )
    dates = [date(2022, 1, 3), date(2022, 1, 3), date(2022, 1, 3), date(2022, 1, 4)]
    fwd_ret = np.array([-0.03, 0.005, 0.04, 0.025])

    metrics = evaluate_predictions(y_true, proba, fwd_ret=fwd_ret, dates=dates)

    assert metrics["accuracy"] == pytest.approx(0.75)
    # Recalls: SELL=1.0, HOLD=1.0, BUY=0.5 -> balanced_accuracy = 2.5 / 3
    assert metrics["balanced_accuracy"] == pytest.approx((1.0 + 1.0 + 0.5) / 3.0)
    # Row-normalised confusion rows sum to 1.0.
    assert np.allclose(metrics["confusion_norm"].sum(axis=1), 1.0)
    assert metrics["confusion_counts"].tolist() == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 1],
    ]
    assert np.isfinite(metrics["multi_logloss"])

    # Date-first averaging for HOLD predictions:
    # 2022-01-03 has 1 HOLD (0.005), 2022-01-04 has 1 HOLD (0.025) -> mean 0.015.
    # Also test unequal counts across dates explicitly:
    buy_ret = mean_fwd_ret_by_predicted_class(
        y_pred=[2, 2, 2],
        fwd_ret=[0.04, 0.06, 0.01],
        dates=[date(2022, 1, 3), date(2022, 1, 3), date(2022, 1, 4)],
    )
    # Date 1 mean = 0.05, Date 2 mean = 0.01 -> across-date mean = 0.03 (not 0.11/3).
    assert buy_ret["BUY"]["mean_ret"] == pytest.approx(0.03)
    assert buy_ret["BUY"]["n_preds"] == 3
    assert buy_ret["BUY"]["n_dates"] == 2


def test_baselines_sanity() -> None:
    p_hold = baseline_always_hold_proba(5)
    assert np.argmax(p_hold, axis=1).tolist() == [1, 1, 1, 1, 1]

    preds_rand, p_rand = baseline_prior_random([0, 1, 1, 2], 20, seed=42)
    assert p_rand.shape == (20, 3)
    assert np.argmax(p_rand, axis=1).tolist() == preds_rand.tolist()

    X_trend = pd.DataFrame(
        {
            "ma20_vs_ma50": [0.05, -0.05, 0.05, -0.05],
            "ma50_vs_ma200": [0.02, -0.02, -0.02, 0.02],
        }
    )
    p_trend = baseline_trend_rule_proba(X_trend)
    assert np.argmax(p_trend, axis=1).tolist() == [2, 0, 1, 1]
