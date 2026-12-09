"""
tests/test_features_signal.py

Offline synthetic tests for Step 2.3-S2 strictly causal 30-feature matrix:
  (a) prefix invariance across all 30 columns (naming any mismatched column);
  (b) changing flow on day t does not alter features on day t, but alters t+1;
  (c) exact 30 unique columns, warm-up NaN drop on 24 tech/market columns only,
      and missing flows/sentiment remain NaN (never 0).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.signals.features_signal import (
    CALENDAR_FEATURE_COLUMNS,
    FLOW_FEATURE_COLUMNS,
    MARKET_SECTOR_FEATURE_COLUMNS,
    OSCILLATOR_FEATURE_COLUMNS,
    SENTIMENT_FEATURE_COLUMNS,
    SIGNAL_FEATURE_COLUMNS,
    TECHNICAL_MARKET_COLUMNS,
    TREND_FEATURE_COLUMNS,
    VOL_VOLUME_FEATURE_COLUMNS,
    build_signal_features,
)


def _make_synthetic_inputs(
    n_days: int = 320,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [d.date() for d in pd.bdate_range("2025-01-01", periods=n_days)]

    sector_map = {
        "AAA": "IT",
        "BBB": "IT",
        "CCC": "Energy",
    }

    panel_rows: list[dict] = []
    for sym, base_price in (("AAA", 1000.0), ("BBB", 2000.0), ("CCC", 500.0)):
        rets = rng.normal(0.0005, 0.015, size=n_days)
        closes = base_price * np.cumprod(1.0 + rets)
        vols = rng.integers(100_000, 500_000, size=n_days)
        for d, c, v in zip(dates, closes, vols):
            panel_rows.append({"symbol": sym, "trade_date": d, "close": float(c), "volume": float(v)})
    panel = pd.DataFrame(panel_rows)

    idx_rets = rng.normal(0.0004, 0.01, size=n_days)
    idx_closes = 20000.0 * np.cumprod(1.0 + idx_rets)
    index_df = pd.DataFrame({"trade_date": dates, "close": idx_closes})

    # Flows available from day 200 onward so early days have NaN and later days have valid z-scores.
    flow_dates = dates[200:]
    flows_df = pd.DataFrame(
        {
            "trade_date": flow_dates,
            "fii_net": rng.normal(0.0, 1500.0, size=len(flow_dates)),
            "dii_net": rng.normal(200.0, 1200.0, size=len(flow_dates)),
        }
    )

    # Sparse sentiment: only every 5th day has news (others must stay NaN, not 0).
    sent_rows = []
    for i in range(240, n_days, 5):
        sent_rows.append(
            {
                "symbol": "AAA",
                "trade_date": dates[i],
                "finbert_score": float(rng.uniform(-0.8, 0.8)),
                "vader_score": float(rng.uniform(-0.5, 0.5)),
                "n_articles": int(rng.integers(1, 6)),
            }
        )
    sentiment_df = pd.DataFrame(sent_rows)
    return panel, index_df, sector_map, flows_df, sentiment_df


def test_prefix_invariance_all_30_columns() -> None:
    panel, index_df, sector_map, flows_df, sentiment_df = _make_synthetic_inputs()
    unique_dates = sorted(panel["trade_date"].unique())
    cutoff_date: date = unique_dates[280]

    full = build_signal_features(
        panel=panel,
        index_df=index_df,
        sector_map=sector_map,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
    )

    trunc = build_signal_features(
        panel=panel[panel["trade_date"] <= cutoff_date],
        index_df=index_df[index_df["trade_date"] <= cutoff_date],
        sector_map=sector_map,
        flows_df=flows_df[flows_df["trade_date"] <= cutoff_date],
        sentiment_df=sentiment_df[sentiment_df["trade_date"] <= cutoff_date],
    )

    assert not trunc.empty
    mismatched: list[str] = []
    for sym in ("AAA", "BBB", "CCC"):
        for col in SIGNAL_FEATURE_COLUMNS:
            v_full = full.loc[(sym, cutoff_date), col]
            v_trunc = trunc.loc[(sym, cutoff_date), col]
            if not np.isclose(v_full, v_trunc, rtol=1e-12, atol=1e-12, equal_nan=True):
                mismatched.append(f"{col} ({sym}: full={v_full}, trunc={v_trunc})")

    assert not mismatched, f"Prefix invariance failed for columns: {mismatched}"


def test_flow_lag_one_trading_day() -> None:
    panel, index_df, sector_map, flows_df, sentiment_df = _make_synthetic_inputs()
    unique_dates = sorted(panel["trade_date"].unique())
    day_t = unique_dates[280]
    day_t_plus_1 = unique_dates[281]

    base = build_signal_features(
        panel=panel,
        index_df=index_df,
        sector_map=sector_map,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
    )

    perturbed_flows = flows_df.copy()
    mask_t = perturbed_flows["trade_date"] == day_t
    assert mask_t.any()
    perturbed_flows.loc[mask_t, "fii_net"] += 50_000.0
    perturbed_flows.loc[mask_t, "dii_net"] -= 40_000.0

    perturbed = build_signal_features(
        panel=panel,
        index_df=index_df,
        sector_map=sector_map,
        flows_df=perturbed_flows,
        sentiment_df=sentiment_df,
    )

    # Day t must be completely unchanged across all 30 columns.
    for col in SIGNAL_FEATURE_COLUMNS:
        assert np.isclose(
            base.loc[("AAA", day_t), col],
            perturbed.loc[("AAA", day_t), col],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ), f"Flow on day t leaked into day t column {col}"

    # Day t+1 must reflect the change in both fii_net_5d and dii_net_5d.
    for col in FLOW_FEATURE_COLUMNS:
        v_base = base.loc[("AAA", day_t_plus_1), col]
        v_pert = perturbed.loc[("AAA", day_t_plus_1), col]
        assert pd.notna(v_base) and pd.notna(v_pert)
        assert not np.isclose(v_base, v_pert, rtol=1e-6, atol=1e-6), (
            f"Expected {col} on day t+1 to change when day t flow changed"
        )


def test_column_count_nan_policy_and_peer_exclusion() -> None:
    assert len(TREND_FEATURE_COLUMNS) == 9
    assert len(OSCILLATOR_FEATURE_COLUMNS) == 4
    assert len(VOL_VOLUME_FEATURE_COLUMNS) == 4
    assert len(MARKET_SECTOR_FEATURE_COLUMNS) == 7
    assert len(CALENDAR_FEATURE_COLUMNS) == 2
    assert len(FLOW_FEATURE_COLUMNS) == 2
    assert len(SENTIMENT_FEATURE_COLUMNS) == 2
    assert len(TECHNICAL_MARKET_COLUMNS) == 24
    assert len(SIGNAL_FEATURE_COLUMNS) == 30
    assert len(set(SIGNAL_FEATURE_COLUMNS)) == 30

    panel, index_df, sector_map, _, _ = _make_synthetic_inputs()
    out = build_signal_features(
        panel=panel,
        index_df=index_df,
        sector_map=sector_map,
        flows_df=None,
        sentiment_df=None,
    )

    assert list(out.columns) == SIGNAL_FEATURE_COLUMNS
    assert not out.empty
    # Technical/market (24) and calendar (2) have no NaNs after warm-up drop.
    assert out[TECHNICAL_MARKET_COLUMNS + CALENDAR_FEATURE_COLUMNS].isna().sum().sum() == 0
    # Missing flows and sentiment remain NaN (never fabricated as 0).
    assert out[FLOW_FEATURE_COLUMNS + SENTIMENT_FEATURE_COLUMNS].isna().all().all()

    # Sector peer return must exclude self: AAA and BBB are both in IT,
    # so on any date AAA's sector_ret_20d equals BBB's ret_20d.
    sample_date = out.index.get_level_values("trade_date").max()
    assert out.loc[("AAA", sample_date), "sector_ret_20d"] == pytest.approx(
        out.loc[("BBB", sample_date), "ret_20d"]
    )
    assert out.loc[("BBB", sample_date), "sector_ret_20d"] == pytest.approx(
        out.loc[("AAA", sample_date), "ret_20d"]
    )
    # CCC is the sole Energy stock -> no peers -> 0.0.
    assert out.loc[("CCC", sample_date), "sector_ret_20d"] == pytest.approx(0.0)
