"""
tests/test_risk.py

Synthetic unit tests for Step 2.3-S7 composite risk scoring (`src/signals/risk.py`).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.signals.risk import (
    beta_252d,
    max_drawdown_252d,
    neg_sentiment_freq_30d,
    normalise,
    realised_vol_30d,
    renormalise_weights,
    risk_rating_from_score,
    risk_scores_for_date,
)


def _make_synthetic_panel_and_index(
    n_days: int = 265,
    end_date: date = date(2026, 12, 4),
    extra_future_days: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total_days = n_days + extra_future_days
    # Use business days ending at `end_date` for first `n_days`, then future business days after
    pre_dates = pd.bdate_range(end=end_date, periods=n_days).date.tolist()
    if extra_future_days > 0:
        future_dates = pd.bdate_range(
            start=end_date + timedelta(days=1), periods=extra_future_days
        ).date.tolist()
        dates = pre_dates + future_dates
    else:
        dates = pre_dates

    rng = np.random.default_rng(settings.RANDOM_SEED)
    idx_rets = rng.normal(0.0004, 0.01, size=len(dates))
    idx_close = 20000.0 * np.cumprod(1.0 + idx_rets)
    index_df = pd.DataFrame({"trade_date": dates, "close": idx_close})

    rows = []
    # FULL: >=252 days
    s1_rets = 1.2 * idx_rets + rng.normal(0.0, 0.005, size=len(dates))
    s1_close = 1000.0 * np.cumprod(1.0 + s1_rets)
    for d, c in zip(dates, s1_close):
        rows.append({"symbol": "FULL", "trade_date": d, "close": float(c)})

    # SHORT: only 150 days before end_date -> Unknown
    short_start = max(0, n_days - 150)
    for d, c in zip(dates[short_start:], s1_close[short_start:]):
        rows.append({"symbol": "SHORT", "trade_date": d, "close": float(c)})

    panel = pd.DataFrame(rows).set_index(["symbol", "trade_date"]).sort_index()

    # Sentiment rows for FULL (6 days in last 30 calendar days before end_date, plus optional future rows)
    sent_rows = []
    for k, score in enumerate([-0.4, -0.2, 0.3, -0.5, 0.1, -0.3]):
        sent_rows.append(
            {
                "symbol": "FULL",
                "trade_date": end_date - timedelta(days=2 * k + 1),
                "finbert_score": score,
                "n_articles": 2,
            }
        )
    if extra_future_days > 0:
        for k in range(1, extra_future_days + 1):
            sent_rows.append(
                {
                    "symbol": "FULL",
                    "trade_date": end_date + timedelta(days=k),
                    "finbert_score": -0.95,
                    "n_articles": 10,
                }
            )
    sent_df = pd.DataFrame(sent_rows)
    return panel, index_df, sent_df


def test_constant_price_gives_zero_vol_and_zero_mdd() -> None:
    prices = np.full(60, 150.0)
    assert realised_vol_30d(prices) == pytest.approx(0.0, abs=1e-12)
    assert max_drawdown_252d(prices) == pytest.approx(0.0, abs=1e-12)


def test_beta_252d_is_two_when_stock_is_2x_index_returns() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(end="2026-12-04", periods=252).date
    idx_ret = pd.Series(rng.normal(0.0, 0.012, size=len(dates)), index=dates)
    stock_ret = 2.0 * idx_ret
    assert beta_252d(stock_ret, idx_ret) == pytest.approx(2.0, abs=1e-9)


def test_known_drawdown_series() -> None:
    # Peak 120, trough 75 -> (120 - 75) / 120 = 0.375
    prices = [100.0, 120.0, 90.0, 110.0, 75.0, 105.0]
    assert max_drawdown_252d(prices) == pytest.approx(0.375, abs=1e-12)


def test_weights_sum_to_one_after_renormalisation() -> None:
    w_no_sent = renormalise_weights(["vol", "beta", "mdd"])
    assert set(w_no_sent.keys()) == {"vol", "beta", "mdd"}
    assert sum(w_no_sent.values()) == pytest.approx(1.0, abs=1e-12)

    w_all = renormalise_weights(["vol", "beta", "mdd", "neg_sent"])
    assert sum(w_all.values()) == pytest.approx(1.0, abs=1e-12)


def test_normalise_and_rating_cut_thresholds() -> None:
    assert normalise(0.0, 0.1, 0.5) == pytest.approx(0.0)
    assert normalise(0.3, 0.1, 0.5) == pytest.approx(50.0)
    assert normalise(0.9, 0.1, 0.5) == pytest.approx(100.0)

    assert risk_rating_from_score(32.99) == "Low"
    assert risk_rating_from_score(33.0) == "Medium"
    assert risk_rating_from_score(66.0) == "Medium"
    assert risk_rating_from_score(66.01) == "High"
    assert risk_rating_from_score(float("nan")) == "Unknown"


def test_neg_sentiment_freq_30d_requires_five_news_days() -> None:
    as_of = date(2026, 12, 4)
    few = pd.DataFrame(
        [
            {"symbol": "AAA", "trade_date": as_of - timedelta(days=i), "finbert_score": -0.5}
            for i in range(4)
        ]
    )
    assert np.isnan(neg_sentiment_freq_30d(few, "AAA", as_of))

    enough = pd.DataFrame(
        [
            {"symbol": "AAA", "trade_date": as_of - timedelta(days=i), "finbert_score": s}
            for i, s in enumerate([-0.5, -0.2, 0.1, 0.4, -0.3])
        ]
    )
    # 3 of 5 are < -0.1
    assert neg_sentiment_freq_30d(enough, "AAA", as_of) == pytest.approx(0.6)


def test_under_252_days_is_unknown_and_future_rows_do_not_change_score() -> None:
    ds = date(2026, 12, 4)
    panel_fut, index_fut, sent_fut = _make_synthetic_panel_and_index(
        n_days=265, end_date=ds, extra_future_days=10
    )
    panel_base = panel_fut.loc[
        pd.to_datetime(panel_fut.index.get_level_values("trade_date")).date <= ds
    ].copy()
    index_base = index_fut.loc[index_fut["trade_date"] <= ds].copy()
    sent_base = sent_fut.loc[sent_fut["trade_date"] <= ds].copy()

    df_base = risk_scores_for_date(ds.isoformat(), panel_base, index_base, sent_base)
    df_fut = risk_scores_for_date(ds.isoformat(), panel_fut, index_fut, sent_fut)

    short_row = df_base.loc[df_base["symbol"] == "SHORT"].iloc[0]
    assert np.isnan(short_row["risk_score"])
    assert short_row["risk_rating"] == "Unknown"

    full_base = df_base.loc[df_base["symbol"] == "FULL"].iloc[0]
    full_fut = df_fut.loc[df_fut["symbol"] == "FULL"].iloc[0]
    assert np.isfinite(full_base["risk_score"])
    assert full_base["risk_score"] == pytest.approx(full_fut["risk_score"], abs=1e-12)
    assert full_base["risk_rating"] == full_fut["risk_rating"]
    assert full_base["neg_sent_freq"] == pytest.approx(full_fut["neg_sent_freq"], abs=1e-12)


def test_rejects_non_trading_day() -> None:
    panel, index_df, sent_df = _make_synthetic_panel_and_index(n_days=265, end_date=date(2026, 12, 4))
    with pytest.raises(ValueError, match="non-trading day"):
        risk_scores_for_date("2026-12-06", panel, index_df, sent_df)


def test_injected_3x_bar_marks_unknown_while_clean_series_unchanged() -> None:
    ds = date(2026, 12, 4)
    panel, index_df, sent_df = _make_synthetic_panel_and_index(n_days=265, end_date=ds)

    clean_df = risk_scores_for_date(ds.isoformat(), panel, index_df, sent_df)
    clean_full = clean_df.loc[clean_df["symbol"] == "FULL"].iloc[0]
    assert np.isfinite(clean_full["risk_score"])
    assert clean_full["risk_rating"] in ("Low", "Medium", "High")
    assert clean_full["components_used"] != "suspect_data"

    # Inject a 3x glitch bar 5 trading days before ds on the calm FULL series
    glitch_panel = panel.copy()
    full_dates = sorted(glitch_panel.loc["FULL"].index)
    target_date = full_dates[-5]
    glitch_panel.loc[("FULL", target_date), "close"] *= 3.0

    guarded_df = risk_scores_for_date(ds.isoformat(), glitch_panel, index_df, sent_df)
    guarded_full = guarded_df.loc[guarded_df["symbol"] == "FULL"].iloc[0]
    assert np.isnan(guarded_full["risk_score"])
    assert guarded_full["risk_rating"] == "Unknown"
    assert guarded_full["components_used"] == "suspect_data"

    # Clean sibling stock (if any) or clean re-evaluation remains unchanged
    recheck_df = risk_scores_for_date(ds.isoformat(), panel, index_df, sent_df)
    recheck_full = recheck_df.loc[recheck_df["symbol"] == "FULL"].iloc[0]
    assert recheck_full["risk_score"] == pytest.approx(clean_full["risk_score"], abs=1e-12)
    assert recheck_full["risk_rating"] == clean_full["risk_rating"]
