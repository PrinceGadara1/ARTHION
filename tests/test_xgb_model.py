"""
tests/test_xgb_model.py

Offline synthetic unit tests for Step 2.2-S5 pooled XGBoost walk-forward model:
  - Planted signal gives directional accuracy well above 55%
  - Pure noise gives directional accuracy around 50% +/- 3%
  - Shuffled labels inside training windows collapse accuracy toward ~50%
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.metrics import directional_accuracy
from src.forecasting.walkforward import run_walk_forward
from src.forecasting.xgb_model import extract_gain_importance, fit_xgb_pair, xgb_fit_predict


def _make_synthetic_model_panel(
    *,
    planted_signal: bool,
    n_symbols: int = 6,
    n_days: int = 240,
    seed: int = settings.RANDOM_SEED,
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    dates = [ts.date() for ts in pd.bdate_range("2021-01-04", periods=n_days)]
    feature_cols = [f"f_{i}" for i in range(6)]

    rows: list[dict] = []
    for sym_idx in range(n_symbols):
        sym = f"SYM{sym_idx}"
        feats = rng.normal(0.0, 1.0, size=(n_days, len(feature_cols)))
        noise = rng.normal(0.0, 0.008, size=n_days)
        if planted_signal:
            raw_sig = 0.015 * np.tanh(feats[:, 0]) + 0.010 * np.sign(feats[:, 1])
            ret_next = raw_sig + noise
        else:
            ret_next = noise

        for d_idx, d in enumerate(dates):
            row = {
                "symbol": sym,
                "trade_date": d,
                "close": 100.0 + float(sym_idx),
                "target_ret_next": float(ret_next[d_idx]),
                "target_up": float(ret_next[d_idx] > 0.0),
            }
            for f_idx, col in enumerate(feature_cols):
                row[col] = float(feats[d_idx, f_idx])
            rows.append(row)

    panel = pd.DataFrame(rows).set_index(["symbol", "trade_date"]).sort_index()
    return panel, feature_cols


def test_xgb_planted_signal_gives_accuracy_well_above_55():
    panel, feature_cols = _make_synthetic_model_panel(planted_signal=True, seed=42)

    preds = run_walk_forward(
        panel,
        feature_cols=feature_cols,
        fit_predict_fn=xgb_fit_predict,
        test_start="2021-07-01",
        test_end="2021-12-03",
        retrain_every=40,
        gap=1,
        train_window=120,
    )

    aligned = preds.join(panel[["target_up", "target_ret_next"]], how="inner")
    acc = directional_accuracy(
        aligned["target_up"].to_numpy(),
        (aligned["prob_up"].to_numpy() >= 0.5).astype(int),
    )

    assert acc > 0.65
    assert aligned["prob_up"].between(0.0, 1.0).all()
    assert np.isfinite(aligned["pred_ret"]).all()
    assert np.isfinite(aligned["pred_close"]).all()


def test_xgb_pure_noise_gives_accuracy_near_50_percent():
    panel, feature_cols = _make_synthetic_model_panel(planted_signal=False, seed=42)

    preds = run_walk_forward(
        panel,
        feature_cols=feature_cols,
        fit_predict_fn=xgb_fit_predict,
        test_start="2021-07-01",
        test_end="2021-12-03",
        retrain_every=40,
        gap=1,
        train_window=120,
    )

    aligned = preds.join(panel[["target_up"]], how="inner")
    acc = directional_accuracy(
        aligned["target_up"].to_numpy(),
        (aligned["prob_up"].to_numpy() >= 0.5).astype(int),
    )

    assert 0.47 <= acc <= 0.53


def test_xgb_shuffled_labels_collapses_planted_signal_and_extracts_importance():
    panel, feature_cols = _make_synthetic_model_panel(planted_signal=True, seed=7)

    preds = run_walk_forward(
        panel,
        feature_cols=feature_cols,
        fit_predict_fn=lambda tr, te, cols: xgb_fit_predict(tr, te, cols, shuffle_labels=True),
        test_start="2021-07-01",
        test_end="2021-12-03",
        retrain_every=40,
        gap=1,
        train_window=120,
    )

    aligned = preds.join(panel[["target_up"]], how="inner")
    acc = directional_accuracy(
        aligned["target_up"].to_numpy(),
        (aligned["prob_up"].to_numpy() >= 0.5).astype(int),
    )
    assert 0.45 <= acc <= 0.55

    # Verify gain importance extraction covers all feature_cols
    clf, _ = fit_xgb_pair(panel.iloc[:600], feature_cols)
    imp = extract_gain_importance(clf, feature_cols)
    assert set(imp.keys()) == set(feature_cols)
