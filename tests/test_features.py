"""
tests/test_features.py

Offline synthetic unit tests for Step 2.2-S3 dataset and feature engineering:
  - UTC -> IST trade_date conversion
  - Zero inf values and warm-up NaN dropping
  - No cross-symbol contamination
  - Strict forward-leakage test (perturbing rows > t never changes features <= t)
  - >20% jump row dropping in features and targets
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.forecasting.dataset import to_trade_date
from src.forecasting.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    align_features_and_targets,
    build_features,
    make_targets,
)


def _make_synthetic_panel(
    symbols: list[str],
    n_days: int = 90,
    seed: int = 42,
    start: str = "2021-06-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    bdates = pd.bdate_range(start, periods=n_days, tz="Asia/Kolkata")
    utc_ts = bdates.tz_convert("UTC")

    rows: list[dict] = []
    for sym_idx, sym in enumerate(symbols):
        rets = rng.normal(0.0005, 0.012, size=n_days)
        closes = (100.0 + 50.0 * sym_idx) * np.exp(np.cumsum(rets))
        vols = rng.integers(100_000, 500_000, size=n_days)
        for ts, c, v in zip(utc_ts, closes, vols):
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": to_trade_date(ts),
                    "open": float(c * 0.995),
                    "high": float(c * 1.01),
                    "low": float(c * 0.99),
                    "close": float(c),
                    "volume": float(v),
                    "vwap": float(c),
                }
            )

    panel = pd.DataFrame(rows).set_index(["symbol", "trade_date"]).sort_index()
    idx_rets = rng.normal(0.0004, 0.008, size=n_days)
    idx_closes = 15000.0 * np.exp(np.cumsum(idx_rets))
    index_df = pd.DataFrame(
        {
            "trade_date": [to_trade_date(ts) for ts in utc_ts],
            "close": idx_closes,
        }
    )
    return panel, index_df


def test_to_trade_date_utc_to_ist():
    assert to_trade_date(pd.Timestamp("2021-07-25 18:30:00", tz="UTC")) == date(2021, 7, 26)
    assert to_trade_date("2021-07-25 18:29:59Z") == date(2021, 7, 25)


def test_build_features_has_no_inf_no_targets_and_no_cross_symbol_contamination():
    panel_two, index_df = _make_synthetic_panel(["RELIANCE", "TCS"], n_days=90, seed=42)
    sector_map = {"RELIANCE": "Energy", "TCS": "IT"}

    feats_two = build_features(panel_two, index_df=index_df, sector_map=sector_map)

    assert list(feats_two.columns) == FEATURE_COLUMNS
    for tcol in TARGET_COLUMNS:
        assert tcol not in feats_two.columns
    assert not feats_two.empty
    assert not np.isinf(feats_two.to_numpy(dtype=float)).any()
    assert not feats_two.isna().any().any()

    # Corrupting TCS prices must not change RELIANCE features when in separate sectors
    panel_mod = panel_two.copy()
    panel_mod.loc["TCS", "close"] = panel_mod.loc["TCS", "close"].to_numpy() * 10.0
    feats_mod = build_features(panel_mod, index_df=index_df, sector_map=sector_map)

    pd.testing.assert_frame_equal(feats_two.loc["RELIANCE"], feats_mod.loc["RELIANCE"])


def test_sector_ret_1d_excludes_self():
    panel, index_df = _make_synthetic_panel(["RELIANCE", "ONGC"], n_days=80, seed=42)
    sector_map = {"RELIANCE": "Energy", "ONGC": "Energy"}

    feats = build_features(panel, index_df=index_df, sector_map=sector_map)
    rel_sector = feats.loc["RELIANCE", "sector_ret_1d"]
    ongc_ret = feats.loc["ONGC", "ret_1d"]
    pd.testing.assert_series_equal(rel_sector, ongc_ret, check_names=False)


def test_leak_test_perturbing_future_rows_leaves_past_features_unchanged():
    panel, index_df = _make_synthetic_panel(["RELIANCE", "ONGC", "TCS"], n_days=100, seed=7)
    sector_map = {"RELIANCE": "Energy", "ONGC": "Energy", "TCS": "IT"}

    feats_orig = build_features(panel, index_df=index_df, sector_map=sector_map)

    all_dates = sorted(panel.index.get_level_values("trade_date").unique())
    cutoff_t = all_dates[75]

    perturbed_panel = panel.copy()
    future_mask = perturbed_panel.index.get_level_values("trade_date") > cutoff_t
    perturbed_panel.loc[future_mask, ["open", "high", "low", "close"]] *= 3.0
    perturbed_panel.loc[future_mask, "volume"] *= 5.0

    perturbed_index = index_df.copy()
    perturbed_index.loc[perturbed_index["trade_date"] > cutoff_t, "close"] *= 2.5

    feats_pert = build_features(perturbed_panel, index_df=perturbed_index, sector_map=sector_map)

    orig_le_t = feats_orig[feats_orig.index.get_level_values("trade_date") <= cutoff_t]
    pert_le_t = feats_pert[feats_pert.index.get_level_values("trade_date") <= cutoff_t]

    assert not orig_le_t.empty
    pd.testing.assert_frame_equal(orig_le_t, pert_le_t)


def test_twenty_percent_jump_rows_are_dropped():
    panel, index_df = _make_synthetic_panel(["RELIANCE"], n_days=90, seed=11)
    sector_map = {"RELIANCE": "Energy"}

    dates = sorted(panel.index.get_level_values("trade_date").unique())
    jump_date = dates[70]
    prev_date = dates[69]
    jump_idx = ("RELIANCE", jump_date)

    # Inject a +35% single-day jump on jump_date (so prev_date also has target_ret_next = +35%)
    prev_close = float(panel.loc[("RELIANCE", prev_date), "close"])
    panel.loc[jump_idx, "close"] = prev_close * 1.35

    feats = build_features(panel, index_df=index_df, sector_map=sector_map)
    targets = make_targets(panel)

    # build_features drops the row whose ret_1d > 20%
    assert jump_idx not in feats.index

    # align_features_and_targets also drops prev_date whose target_ret_next > 20%
    X_aligned, y_aligned = align_features_and_targets(feats, targets)
    assert jump_idx not in X_aligned.index
    assert ("RELIANCE", prev_date) not in X_aligned.index
    assert list(y_aligned.columns) == TARGET_COLUMNS
