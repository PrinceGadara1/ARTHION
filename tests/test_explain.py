"""
tests/test_explain.py

Unit tests for Step 2.3-S8 SHAP explanations (`src/signals/explain.py`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.signals.explain import (
    CALENDAR_FEATURES,
    FEATURE_PHRASES,
    explain_context,
    explain_text,
    normalise_shap_values,
    phrase_for_feature,
    shap_for_rows,
    top_drivers,
)
from src.signals.features_signal import SIGNAL_FEATURE_COLUMNS
from src.signals.lgbm_model import fit_lgbm


def _fit_tiny_model(n_rows: int = 120):
    rng = np.random.default_rng(settings.RANDOM_SEED)
    X = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_rows, len(SIGNAL_FEATURE_COLUMNS))),
        columns=SIGNAL_FEATURE_COLUMNS,
    )
    y = rng.integers(0, 3, size=n_rows)
    model = fit_lgbm(
        X,
        y,
        params={"n_estimators": 12, "num_leaves": 7, "min_child_samples": 5},
        class_weight="balanced",
        seed=settings.RANDOM_SEED,
    )
    return model, X


def test_shap_additivity_against_raw_margins() -> None:
    model, X = _fit_tiny_model()
    X_sub = X.iloc[:15]

    shap_vals, base_vals = shap_for_rows(model, X_sub)
    assert shap_vals.shape == (len(X_sub), len(SIGNAL_FEATURE_COLUMNS), 3)
    assert base_vals.shape == (3,)

    raw_margins = model.predict(X_sub, raw_score=True)
    reconstructed = shap_vals.sum(axis=1) + base_vals[None, :]
    assert np.allclose(reconstructed, raw_margins, atol=1e-5)


def test_shape_normaliser_handles_list_and_3d_forms() -> None:
    rng = np.random.default_rng(99)
    n, f, k = 6, len(SIGNAL_FEATURE_COLUMNS), 3
    arr_3d = rng.normal(size=(n, f, k))
    list_form = [arr_3d[:, :, c] for c in range(k)]

    out_from_list = normalise_shap_values(list_form, n_rows=n, n_features=f, n_classes=k)
    out_from_3d = normalise_shap_values(arr_3d, n_rows=n, n_features=f, n_classes=k)

    assert out_from_list.shape == (n, f, k)
    assert out_from_3d.shape == (n, f, k)
    assert np.allclose(out_from_list, out_from_3d)


def test_every_feature_has_a_phrase_and_fallback_works() -> None:
    assert set(SIGNAL_FEATURE_COLUMNS).issubset(set(FEATURE_PHRASES.keys()))
    for feat in SIGNAL_FEATURE_COLUMNS:
        p = phrase_for_feature(feat, 0.25)
        assert isinstance(p, str) and len(p) > 0

    assert "oversold" in phrase_for_feature("rsi_14", 22.0).lower()
    assert "overbought" in phrase_for_feature("rsi_14", 78.0).lower()
    assert "unavailable" in phrase_for_feature("sent_3d_mean", float("nan")).lower()
    assert phrase_for_feature("unknown_feature_xyz", 1.234) == "unknown_feature_xyz=1.23"


def test_top_drivers_sorted_and_shares_sum_le_100() -> None:
    model, X = _fit_tiny_model()
    shap_vals, _ = shap_for_rows(model, X.iloc[:5])

    drivers = top_drivers(shap_vals[0], X.iloc[0], predicted_class=2, k=5)
    assert len(drivers) == 5
    abs_shaps = [abs(d["shap"]) for d in drivers]
    assert abs_shaps == sorted(abs_shaps, reverse=True)
    shares = [d["share_pct"] for d in drivers]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) <= 100.0 + 1e-9

    all_drivers = top_drivers(shap_vals[0], X.iloc[0], predicted_class=2, k=len(SIGNAL_FEATURE_COLUMNS))
    assert all(d["feature"] not in CALENDAR_FEATURES for d in all_drivers)
    excluded_pct, _ = explain_context(shap_vals[0], X.iloc[0], predicted_class=2)
    assert sum(d["share_pct"] for d in all_drivers) + excluded_pct == pytest.approx(100.0, abs=1e-6)

    sentence = explain_text("BUY", drivers[:3])
    assert sentence.startswith("The model recommends BUY because ")
    assert sentence.endswith(".")


def test_wrong_column_order_raises() -> None:
    model, X = _fit_tiny_model()
    shuffled_cols = list(reversed(SIGNAL_FEATURE_COLUMNS))
    X_shuffled = X[shuffled_cols]
    with pytest.raises(ValueError, match="SIGNAL_FEATURE_COLUMNS"):
        shap_for_rows(model, X_shuffled)


def test_nan_and_calendar_features_excluded_and_footnote_appended() -> None:
    x_row = pd.Series({c: 0.1 for c in SIGNAL_FEATURE_COLUMNS})
    x_row["dii_net_5d"] = float("nan")
    x_row["sent_3d_mean"] = float("nan")
    x_row["day_of_week"] = 2.0
    x_row["month"] = 12.0

    # Construct 3D SHAP where NaN (dii_net_5d) and calendar (month) dominate (>= 50% total |SHAP|)
    shap_row = np.full((len(SIGNAL_FEATURE_COLUMNS), 3), 0.01, dtype=float)
    dii_idx = SIGNAL_FEATURE_COLUMNS.index("dii_net_5d")
    month_idx = SIGNAL_FEATURE_COLUMNS.index("month")
    dow_idx = SIGNAL_FEATURE_COLUMNS.index("day_of_week")
    ret_idx = SIGNAL_FEATURE_COLUMNS.index("ret_5d")
    vol_idx = SIGNAL_FEATURE_COLUMNS.index("vol_20d")
    rsi_idx = SIGNAL_FEATURE_COLUMNS.index("rsi_14")

    shap_row[dii_idx, 2] = 0.50
    shap_row[month_idx, 2] = 0.30
    shap_row[dow_idx, 2] = 0.20
    shap_row[ret_idx, 2] = 0.15
    shap_row[vol_idx, 2] = 0.10
    shap_row[rsi_idx, 2] = 0.08

    drivers = top_drivers(shap_row, x_row, predicted_class=2, k=3)
    driver_feats = [d["feature"] for d in drivers]
    assert driver_feats == ["ret_5d", "vol_20d", "rsi_14"]
    assert "dii_net_5d" not in driver_feats
    assert "sent_3d_mean" not in driver_feats
    assert "month" not in driver_feats
    assert "day_of_week" not in driver_feats

    # Share stays relative to all 30 features (sum < 100%)
    total_abs = float(np.sum(np.abs(shap_row[:, 2])))
    assert drivers[0]["share_pct"] == pytest.approx(100.0 * 0.15 / total_abs, abs=1e-6)

    text = explain_text("BUY", drivers, shap_row=shap_row, x_row=x_row, predicted_class=2)
    assert "of the model's reasoning rests on calendar or missing-data effects)" in text
    assert text.count("FII/DII and news-sentiment inputs were unavailable for this date.") == 1


def test_explain_text_identifies_exact_missing_input_group() -> None:
    shap_row = np.full((len(SIGNAL_FEATURE_COLUMNS), 3), 0.01, dtype=float)
    base_row = pd.Series({c: 0.1 for c in SIGNAL_FEATURE_COLUMNS})
    drivers = top_drivers(shap_row, base_row, predicted_class=1, k=3)

    # 1. Neither missing -> no footnote
    t_none = explain_text("HOLD", drivers, shap_row=shap_row, x_row=base_row, predicted_class=1)
    assert "unavailable" not in t_none

    # 2. Sentiment only missing
    x_sent = base_row.copy()
    x_sent["sent_3d_mean"] = float("nan")
    t_sent = explain_text("HOLD", drivers, shap_row=shap_row, x_row=x_sent, predicted_class=1)
    assert "News-sentiment inputs were unavailable for this date." in t_sent
    assert "FII/DII" not in t_sent

    # 3. FII/DII only missing
    x_flow = base_row.copy()
    x_flow["fii_net_5d"] = float("nan")
    t_flow = explain_text("HOLD", drivers, shap_row=shap_row, x_row=x_flow, predicted_class=1)
    assert "FII/DII inputs were unavailable for this date." in t_flow
    assert "news-sentiment" not in t_flow

    # 4. Both missing
    x_both = base_row.copy()
    x_both["dii_net_5d"] = float("nan")
    x_both["n_articles_3d"] = float("nan")
    t_both = explain_text("HOLD", drivers, shap_row=shap_row, x_row=x_both, predicted_class=1)
    assert "FII/DII and news-sentiment inputs were unavailable for this date." in t_both

    # 5. Backwards-compatible fallback when caller passes inputs_unavailable=True without x_row
    t_fb = explain_text("HOLD", drivers, inputs_unavailable=True)
    assert "FII/DII or news-sentiment inputs were unavailable for this date." in t_fb


def test_explanation_class_mismatch_raises() -> None:
    x_row = pd.Series({c: 0.1 for c in SIGNAL_FEATURE_COLUMNS})
    shap_row = np.full((len(SIGNAL_FEATURE_COLUMNS), 3), 0.01, dtype=float)
    drivers = top_drivers(shap_row, x_row, predicted_class=1, k=3)
    with pytest.raises(ValueError, match="does not match displayed signal"):
        explain_text("BUY", drivers, shap_row=shap_row, x_row=x_row, predicted_class=1)
