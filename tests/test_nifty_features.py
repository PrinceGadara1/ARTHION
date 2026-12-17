"""
tests/test_nifty_features.py

Offline synthetic tests for macro validation (load_macro) and point-in-time
NIFTY next-day feature & target construction (Step 2.4-S8).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion.load_macro import validate_macro_series
from src.nifty.features_nifty import (
    NIFTY_FEATURE_COLUMNS,
    build_nifty_features,
    make_nifty_target,
)


def _business_days(start: str = "2026-06-01", periods: int = 75) -> list[date]:
    return [d.date() for d in pd.bdate_range(start=start, periods=periods)]


def _make_synthetic_inputs(periods: int = 75) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = _business_days(periods=periods)
    rng = np.random.default_rng(42)

    idx_closes = 24000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.008, size=periods))
    index_df = pd.DataFrame({"trade_date": dates, "close": idx_closes})

    panel_rows = []
    for sym, base_p, base_v in (("RELIANCE", 2800.0, 5_000_000.0), ("TCS", 3900.0, 2_000_000.0)):
        closes = base_p * np.cumprod(1.0 + rng.normal(0.0006, 0.01, size=periods))
        vols = base_v * rng.uniform(0.8, 1.3, size=periods)
        for d, c, v in zip(dates, closes, vols):
            panel_rows.append({"symbol": sym, "trade_date": d, "close": float(c), "volume": float(v)})
    panel = pd.DataFrame(panel_rows)

    flows_df = pd.DataFrame(
        {
            "trade_date": dates,
            "fii_net": rng.normal(200.0, 800.0, size=periods),
            "dii_net": rng.normal(300.0, 600.0, size=periods),
        }
    )

    macro_rows = []
    for series, base in (("SPX", 5500.0), ("INDIAVIX", 14.0), ("USDINR", 84.0), ("BRENT", 75.0)):
        vals = base * np.cumprod(1.0 + rng.normal(0.0002, 0.006, size=periods))
        for d, val in zip(dates, vals):
            macro_rows.append({"series": series, "trade_date": d, "close": float(val)})
    macro_df = pd.DataFrame(macro_rows)
    return index_df, panel, flows_df, macro_df


def test_feature_columns_include_day_of_week_not_month() -> None:
    assert "day_of_week" in NIFTY_FEATURE_COLUMNS
    assert "month" not in NIFTY_FEATURE_COLUMNS


@pytest.mark.parametrize("target_source", ["SPX", "INDIAVIX", "NIFTY", "PANEL", "FLOWS"])
def test_no_lookahead_leak_when_perturbing_t_or_later(target_source: str) -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_inputs(periods=75)
    base = build_nifty_features(index_df, panel, flows_df, macro_df)

    t_date = index_df["trade_date"].iloc[65]  # well past 50d warm-up
    assert base.loc[t_date].notna().all(), f"Unexpected NaNs in base row {t_date}: {base.loc[t_date]}"
    idx_p = index_df.copy()
    panel_p = panel.copy()
    flows_p = flows_df.copy()
    macro_p = macro_df.copy()

    if target_source == "NIFTY":
        idx_p.loc[idx_p["trade_date"] >= t_date, "close"] *= 1.5
    elif target_source == "SPX":
        mask = (macro_p["series"] == "SPX") & (macro_p["trade_date"] >= t_date)
        macro_p.loc[mask, "close"] *= 1.5
    elif target_source == "INDIAVIX":
        mask = (macro_p["series"] == "INDIAVIX") & (macro_p["trade_date"] >= t_date)
        macro_p.loc[mask, "close"] *= 2.0
    elif target_source == "PANEL":
        panel_p.loc[panel_p["trade_date"] >= t_date, "close"] *= 1.4
    elif target_source == "FLOWS":
        flows_p.loc[flows_p["trade_date"] >= t_date, "fii_net"] += 50000.0

    perturbed = build_nifty_features(idx_p, panel_p, flows_p, macro_p)
    pd.testing.assert_series_equal(base.loc[t_date], perturbed.loc[t_date])


def test_monday_t_uses_friday_us_session() -> None:
    dates = _business_days(start="2026-11-30", periods=10)
    # 2026-12-04 is Friday, 2026-12-07 is Monday
    fri = date(2026, 12, 4)
    mon = date(2026, 12, 7)
    assert fri.weekday() == 4
    assert mon.weekday() == 0

    index_df = pd.DataFrame({"trade_date": dates, "close": np.linspace(24000, 24500, len(dates))})
    macro_rows = []
    for d in dates:
        # SPX jumps +5% on Friday 2026-12-04 (from 5000 to 5250) and -10% on Monday
        if d < fri:
            c = 5000.0
        elif d == fri:
            c = 5250.0
        else:
            c = 4725.0
        macro_rows.append({"series": "SPX", "trade_date": d, "close": c})
    macro_df = pd.DataFrame(macro_rows)

    feats = build_nifty_features(index_df, macro_df=macro_df)
    assert feats.loc[mon, "spx_ret_1d"] == pytest.approx(0.05)


def test_us_holiday_carries_previous_session() -> None:
    dates = _business_days(start="2026-11-16", periods=12)
    # Remove Thursday 2026-11-26 from SPX (US Thanksgiving) while India is open Thu & Fri
    thu = date(2026, 11, 26)
    fri = date(2026, 11, 27)
    wed = date(2026, 11, 25)

    index_df = pd.DataFrame({"trade_date": dates, "close": np.linspace(24000, 24500, len(dates))})
    macro_rows = []
    for d in dates:
        if d == thu:
            continue
        c = 5100.0 if d == wed else (5200.0 if d >= fri else 5000.0)
        macro_rows.append({"series": "SPX", "trade_date": d, "close": c})
    macro_df = pd.DataFrame(macro_rows)

    feats = build_nifty_features(index_df, macro_df=macro_df)
    # On Friday, latest SPX session < Fri is Wednesday (+2% from 5000 -> 5100)
    assert feats.loc[fri, "spx_ret_1d"] == pytest.approx(0.02)


def test_nan_macro_day_produces_nan_not_zero() -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_inputs(periods=65)
    t_date = index_df["trade_date"].iloc[60]
    prev_date = index_df["trade_date"].iloc[59]

    # Set USDINR close on prev_date to NaN -> T must get NaN, never 0
    mask = (macro_df["series"] == "USDINR") & (macro_df["trade_date"] == prev_date)
    macro_df.loc[mask, "close"] = np.nan

    feats = build_nifty_features(index_df, panel, flows_df, macro_df)
    assert pd.isna(feats.loc[t_date, "usdinr_ret_1d"])


def test_removing_week_of_usdinr_yields_nan_not_zero_or_ffill() -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_inputs(periods=70)
    # Drop 5 consecutive business days (1 full week) of USDINR
    drop_dates = set(index_df["trade_date"].iloc[55:60])
    macro_cut = macro_df[~((macro_df["series"] == "USDINR") & (macro_df["trade_date"].isin(drop_dates)))].copy()

    feats = build_nifty_features(index_df, panel, flows_df, macro_cut)
    # Day 60 (first day after missing week) has >4 calendar days since last USDINR session -> NaN
    check_date = index_df["trade_date"].iloc[60]
    assert pd.isna(feats.loc[check_date, "usdinr_ret_1d"])


def test_missing_flows_stay_nan_never_zero() -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_inputs(periods=65)
    feats = build_nifty_features(index_df, panel, flows_df=None, macro_df=macro_df)
    assert feats["fii_z_5d"].isna().all()
    assert feats["dii_z_5d"].isna().all()


def test_target_uses_next_day_shift_only() -> None:
    dates = [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4)]
    index_df = pd.DataFrame({"trade_date": dates, "close": [100.0, 105.0, 102.0, 108.0]})

    targets = make_nifty_target(index_df)
    assert list(targets.index) == dates[1:]
    assert targets.loc[date(2026, 12, 2), "y_up"] == 1.0
    assert targets.loc[date(2026, 12, 3), "y_up"] == 0.0
    assert targets.loc[date(2026, 12, 4), "y_up"] == 1.0

    # Perturbing Dec 4 must NOT affect target for Dec 3
    idx_p = index_df.copy()
    idx_p.loc[idx_p["trade_date"] == date(2026, 12, 4), "close"] = 50.0
    targets_p = make_nifty_target(idx_p)
    assert targets_p.loc[date(2026, 12, 3), "y_up"] == 0.0
    assert targets_p.loc[date(2026, 12, 4), "y_up"] == 0.0


def test_validate_macro_series_limits_and_checks() -> None:
    dates = [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)]

    # 30% jump fails SPX (25% limit) but 45% jump passes INDIAVIX (70% limit)
    spx_bad = pd.DataFrame({"series": "SPX", "trade_date": dates, "close": [5000.0, 6500.0, 6550.0]})
    assert not validate_macro_series(spx_bad, "SPX").ok

    vix_ok = pd.DataFrame({"series": "INDIAVIX", "trade_date": dates, "close": [14.0, 20.3, 20.0]})
    assert validate_macro_series(vix_ok, "INDIAVIX").ok

    vix_bad = pd.DataFrame({"series": "INDIAVIX", "trade_date": dates, "close": [14.0, 25.0, 20.0]})
    assert not validate_macro_series(vix_bad, "INDIAVIX").ok

    # Non-positive close fails
    neg = pd.DataFrame({"series": "BRENT", "trade_date": dates, "close": [70.0, 0.0, 72.0]})
    assert not validate_macro_series(neg, "BRENT").ok

    # Duplicate dates fail
    dup = pd.DataFrame(
        {"series": "USDINR", "trade_date": [dates[0], dates[0], dates[1]], "close": [84.0, 84.1, 84.2]}
    )
    assert not validate_macro_series(dup, "USDINR").ok
