"""
tests/test_compare_models.py

Synthetic, offline unit tests for Step 2.2-S9 (src/forecasting/compare_models.py):
- Hand-computed Top-K portfolio cost & net return example
- Zero turnover produces strictly zero transaction cost
- Common (symbol, trade_date) alignment and end-to-end comparison report + PNGs
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.forecasting.compare_models import (
    align_window_predictions,
    run_comparison,
    simulate_top_k_portfolio,
)


def test_cost_model_hand_computed_example() -> None:
    """
    2 stocks (AAA, BBB), top_k=1, cost_bps=10.0 (rate=0.001 per side):
      - Day 0: pick AAA (w={AAA:1}). turnover=1.0 (from flat), cost=0.001, gross=0.02 -> net=0.019
      - Day 1: hold AAA (w={AAA:1}). turnover=0.0, cost=0.0, gross=0.01 -> net=0.010
      - Day 2: switch to BBB (sell AAA 1.0 + buy BBB 1.0). turnover=2.0, cost=0.002, gross=0.03 -> net=0.028
    """
    d0, d1, d2 = date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)
    df = pd.DataFrame(
        [
            {"symbol": "AAA", "trade_date": d0, "prob_up": 0.80, "y_ret": 0.02},
            {"symbol": "BBB", "trade_date": d0, "prob_up": 0.20, "y_ret": -0.05},
            {"symbol": "AAA", "trade_date": d1, "prob_up": 0.70, "y_ret": 0.01},
            {"symbol": "BBB", "trade_date": d1, "prob_up": 0.30, "y_ret": 0.04},
            {"symbol": "AAA", "trade_date": d2, "prob_up": 0.10, "y_ret": -0.02},
            {"symbol": "BBB", "trade_date": d2, "prob_up": 0.90, "y_ret": 0.03},
        ]
    )

    sim = simulate_top_k_portfolio(df, "prob_up", top_k=1, cost_bps=10.0)
    assert len(sim) == 3

    np.testing.assert_allclose(sim["gross_ret"].to_numpy(), [0.02, 0.01, 0.03], atol=1e-12)
    np.testing.assert_allclose(sim["turnover"].to_numpy(), [1.0, 0.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(sim["cost"].to_numpy(), [0.001, 0.0, 0.002], atol=1e-12)
    np.testing.assert_allclose(sim["net_ret"].to_numpy(), [0.019, 0.01, 0.028], atol=1e-12)


def test_zero_turnover_gives_zero_cost() -> None:
    """When portfolio weights stay constant across days, turnover=0 and cost=0 after initial entry."""
    dates = [d.date() for d in pd.bdate_range("2024-01-02", periods=6)]
    rows = []
    for d in dates:
        rows.append({"symbol": "AAA", "trade_date": d, "prob_up": 0.9, "y_ret": 0.005})
        rows.append({"symbol": "BBB", "trade_date": d, "prob_up": 0.8, "y_ret": 0.002})
        rows.append({"symbol": "CCC", "trade_date": d, "prob_up": 0.1, "y_ret": -0.01})

    sim = simulate_top_k_portfolio(pd.DataFrame(rows), "prob_up", top_k=2, cost_bps=25.0)
    # Day 0 enters from cash (turnover 1.0); days 1..5 hold identical {AAA: 0.5, BBB: 0.5} -> zero turnover/cost.
    assert sim["turnover"].iloc[0] == pytest.approx(1.0)
    np.testing.assert_allclose(sim["turnover"].iloc[1:].to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(sim["cost"].iloc[1:].to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        sim["net_ret"].iloc[1:].to_numpy(),
        sim["gross_ret"].iloc[1:].to_numpy(),
        atol=1e-12,
    )


def test_alignment_and_end_to_end_comparison(tmp_path) -> None:
    rng = np.random.default_rng(42)

    def _make_preds(dates, symbols, drop_last_lstm: bool = False):
        xgb_rows, lstm_rows, panel_rows = [], [], []
        for sym in symbols:
            close = 100.0
            for i, d in enumerate(dates):
                r = float(rng.normal(0.0005, 0.01))
                close *= 1.0 + r
                y_up = int(r > 0.0)
                panel_rows.append({"symbol": sym, "trade_date": d, "close": close})
                xgb_rows.append(
                    {
                        "symbol": sym,
                        "trade_date": d,
                        "prob_up": float(rng.uniform(0.3, 0.7)),
                        "pred_ret": float(rng.normal(0.0, 0.005)),
                        "y_up": y_up,
                        "y_ret": r,
                        "fold": 0,
                    }
                )
                if not (drop_last_lstm and sym == symbols[-1] and i == len(dates) - 1):
                    lstm_rows.append(
                        {
                            "symbol": sym,
                            "trade_date": d,
                            "prob_up": float(rng.uniform(0.3, 0.7)),
                            "pred_ret": float(rng.normal(0.0, 0.005)),
                            "y_up": y_up,
                            "y_ret": r,
                            "fold": 0,
                        }
                    )
        return pd.DataFrame(xgb_rows), pd.DataFrame(lstm_rows), pd.DataFrame(panel_rows)

    test_dates = [d.date() for d in pd.bdate_range("2023-01-02", periods=30)]
    hold_dates = [d.date() for d in pd.bdate_range("2025-01-02", periods=20)]
    syms = ("AAA", "BBB", "CCC")

    xgb_t, lstm_t, pan_t = _make_preds(test_dates, syms, drop_last_lstm=True)
    xgb_h, lstm_h, pan_h = _make_preds(hold_dates, syms)
    panel = pd.concat([pan_t, pan_h], ignore_index=True)

    # Check common-row alignment drops the missing LSTM row
    aligned_t = align_window_predictions(xgb_t, lstm_t, panel=panel)
    assert len(aligned_t) == len(lstm_t) == len(xgb_t) - 1

    xgb_t.to_csv(tmp_path / "preds_xgb_test.csv", index=False)
    lstm_t.to_csv(tmp_path / "preds_lstm_test.csv", index=False)
    xgb_h.to_csv(tmp_path / "preds_xgb_holdout.csv", index=False)
    lstm_h.to_csv(tmp_path / "preds_lstm_holdout.csv", index=False)

    # Synthetic NIFTY index spanning test + holdout + 1 extra day
    all_idx_dates = test_dates + hold_dates + [pd.Timestamp("2025-02-05").date()]
    idx_df = pd.DataFrame(
        {
            "trade_date": all_idx_dates,
            "close": 20000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(all_idx_dates)))),
        }
    )
    idx_csv = tmp_path / "nifty50_index.csv"
    idx_df.to_csv(idx_csv, index=False)

    # Optional sentiment era CSV
    era_df = xgb_h[["symbol", "trade_date", "y_up", "y_ret", "fold"]].copy()
    era_df["prob_up_a"] = xgb_h["prob_up"]
    era_df["pred_ret_a"] = xgb_h["pred_ret"]
    era_df["prob_up_b"] = np.clip(xgb_h["prob_up"] + 0.01, 0.0, 1.0)
    era_df["pred_ret_b"] = xgb_h["pred_ret"]
    era_df["has_news"] = np.where(np.arange(len(era_df)) % 3 == 0, 1, 0)
    era_df["finbert_score"] = np.where(era_df["has_news"] == 1, 0.2, np.nan)
    era_df["n_articles"] = np.where(era_df["has_news"] == 1, 2.0, np.nan)
    era_df["sent_3d_mean"] = 0.1
    era_df.to_csv(tmp_path / "preds_xgb_sent_era.csv", index=False)

    res = run_comparison(
        output_dir=tmp_path,
        index_csv=idx_csv,
        cost_bps=10.0,
        top_k=2,
        panel=panel,
    )
    assert res["md_path"].exists()
    assert res["equity_png"].exists()
    assert res["accuracy_png"].exists()
    md_text = res["md_path"].read_text(encoding="utf-8")
    assert "Auto-Generated Findings" in md_text
    assert "Test (2022-2024)" in md_text
    assert "Holdout (2025-latest)" in md_text
    assert "Sentiment Era Comparison" in md_text
