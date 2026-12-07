"""
tests/test_sentiment_features.py

Synthetic, offline unit tests for Step 2.2-S8 (sentiment_features.py & run_multisignal.py):
- Exact join on (symbol, trade_date)
- Missing sentiment stays NaN (never 0, never forward-filled)
- sent_3d_mean uses past 3 trading days only (strictly causal)
- Coverage report warning when era < 60 trading days + synthetic end-to-end multisignal run
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.forecasting.run_multisignal import run_multisignal_from_frames
from src.forecasting.sentiment_features import (
    SENTIMENT_FEATURE_COLUMNS,
    build_sentiment_features,
    write_sentiment_coverage_report,
)


def test_join_on_trade_date_and_nan_preserved() -> None:
    dates = [d.date() for d in pd.bdate_range("2025-01-06", periods=6)]
    idx = pd.MultiIndex.from_product([["RELIANCE", "TCS"], dates], names=["symbol", "trade_date"])

    sentiment_df = pd.DataFrame(
        [
            {
                "symbol": "reliance",
                "trade_date": dates[1],
                "finbert_score": 0.75,
                "vader_score": 0.40,
                "n_articles": 4,
            },
            {
                "symbol": "TCS",
                "trade_date": dates[3],
                "finbert_score": -0.25,
                "vader_score": -0.10,
                "n_articles": 2,
            },
            {
                # Date not in panel should not create extra rows
                "symbol": "RELIANCE",
                "trade_date": pd.Timestamp("2025-02-01").date(),
                "finbert_score": 0.99,
                "vader_score": 0.99,
                "n_articles": 9,
            },
        ]
    )

    feats = build_sentiment_features(idx, sentiment_df)
    assert list(feats.columns) == SENTIMENT_FEATURE_COLUMNS
    assert feats.index.equals(idx.sortlevel()[0])

    # Present rows match exact sentiment values
    assert feats.loc[("RELIANCE", dates[1]), "finbert_score"] == pytest.approx(0.75)
    assert feats.loc[("RELIANCE", dates[1]), "n_articles"] == pytest.approx(4.0)
    assert feats.loc[("RELIANCE", dates[1]), "has_news"] == 1

    assert feats.loc[("TCS", dates[3]), "finbert_score"] == pytest.approx(-0.25)
    assert feats.loc[("TCS", dates[3]), "n_articles"] == pytest.approx(2.0)
    assert feats.loc[("TCS", dates[3]), "has_news"] == 1

    # Missing rows are strictly NaN (never 0, never forward-filled)
    for missing_key in [("RELIANCE", dates[0]), ("RELIANCE", dates[2]), ("RELIANCE", dates[5]), ("TCS", dates[4])]:
        assert np.isnan(feats.loc[missing_key, "finbert_score"])
        assert np.isnan(feats.loc[missing_key, "n_articles"])
        assert feats.loc[missing_key, "has_news"] == 0


def test_rolling_mean_uses_past_rows_only() -> None:
    dates = [d.date() for d in pd.bdate_range("2025-01-06", periods=8)]
    idx = pd.MultiIndex.from_arrays(
        [["RELIANCE"] * len(dates), dates],
        names=["symbol", "trade_date"],
    )

    sentiment_df = pd.DataFrame(
        [
            {"symbol": "RELIANCE", "trade_date": dates[0], "finbert_score": 0.6, "vader_score": 0.0, "n_articles": 1},
            {"symbol": "RELIANCE", "trade_date": dates[2], "finbert_score": -0.3, "vader_score": 0.0, "n_articles": 2},
            {"symbol": "RELIANCE", "trade_date": dates[6], "finbert_score": 0.9, "vader_score": 0.0, "n_articles": 3},
            {"symbol": "RELIANCE", "trade_date": dates[7], "finbert_score": 0.1, "vader_score": 0.0, "n_articles": 1},
        ]
    )

    feats = build_sentiment_features(idx, sentiment_df)
    s3 = feats.loc["RELIANCE", "sent_3d_mean"]

    assert np.isnan(s3.loc[dates[0]])                     # no prior days
    assert s3.loc[dates[1]] == pytest.approx(0.6)         # {d0: 0.6}
    assert s3.loc[dates[2]] == pytest.approx(0.6)         # {d0: 0.6, d1: NaN} -> excludes d2 (-0.3)
    assert s3.loc[dates[3]] == pytest.approx(0.15)        # mean(0.6, -0.3)
    assert s3.loc[dates[4]] == pytest.approx(-0.3)        # {d1: NaN, d2: -0.3, d3: NaN}
    assert s3.loc[dates[5]] == pytest.approx(-0.3)        # {d2: -0.3, d3: NaN, d4: NaN}
    assert np.isnan(s3.loc[dates[6]])                     # {d3, d4, d5} all missing -> NaN (excludes d6)
    assert s3.loc[dates[7]] == pytest.approx(0.9)         # {d4: NaN, d5: NaN, d6: 0.9} -> excludes d7

    # Future-perturbation invariance: mutating rows > dates[4] cannot alter <= dates[4]
    sent_pert = sentiment_df.copy()
    sent_pert.loc[sent_pert["trade_date"] > dates[4], "finbert_score"] = -0.99
    feats_pert = build_sentiment_features(idx, sent_pert)
    pd.testing.assert_frame_equal(
        feats.loc[feats.index.get_level_values("trade_date") <= dates[4]],
        feats_pert.loc[feats_pert.index.get_level_values("trade_date") <= dates[4]],
    )


def test_coverage_warning_and_multisignal_end_to_end(tmp_path) -> None:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    n_days = 130
    dates = [d.date() for d in pd.bdate_range("2024-06-03", periods=n_days)]

    panel_rows = []
    for sym, base in (("RELIANCE", 2500.0), ("TCS", 3600.0)):
        closes = base * np.exp(np.cumsum(rng.normal(0.0005, 0.011, size=n_days)))
        for d, c in zip(dates, closes):
            panel_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "close": float(c),
                    "volume": float(rng.integers(100_000, 900_000)),
                }
            )
    panel = pd.DataFrame(panel_rows)
    index_df = pd.DataFrame(
        {
            "trade_date": dates,
            "close": (22000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, size=n_days)))).astype(float),
        }
    )

    # Era starts in the last 30 trading days (< 60 -> must emit WARNING but still run).
    era_dates = dates[-30:]
    sent_rows = []
    for d in era_dates[::2]:
        sent_rows.append(
            {
                "symbol": "RELIANCE",
                "trade_date": d,
                "finbert_score": float(rng.uniform(-0.8, 0.8)),
                "vader_score": float(rng.uniform(-0.8, 0.8)),
                "n_articles": int(rng.integers(1, 5)),
            }
        )
    sentiment_df = pd.DataFrame(sent_rows)

    cov_path, summary = write_sentiment_coverage_report(
        panel[["symbol", "trade_date"]],
        sentiment_df,
        output_path=tmp_path / "sentiment_coverage.md",
    )
    assert summary["under_60_days"] is True
    assert "WARNING" in cov_path.read_text(encoding="utf-8")

    res = run_multisignal_from_frames(
        panel,
        index_df,
        sentiment_df,
        retrain_every=15,
        train_window=60,
        gap=1,
        output_dir=tmp_path,
    )
    assert res["csv_path"].exists()
    assert res["md_path"].exists()
    assert res["n_news"] > 0

    preds_df = pd.read_csv(res["csv_path"])
    assert {"prob_up_a", "prob_up_b", "has_news", "finbert_score", "sent_3d_mean", "fold"}.issubset(
        preds_df.columns
    )
    assert "WARNING" in res["md_path"].read_text(encoding="utf-8")
    assert "has_news == 1" in res["md_path"].read_text(encoding="utf-8")
