"""
tests/test_walkforward.py

Offline synthetic unit tests for Step 2.2-S4 chronological walk-forward splits.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.walkforward import run_walk_forward, walk_forward_splits


def _synthetic_trading_dates(start: str = "2017-01-02", end: str = "2025-03-31") -> list[date]:
    return [ts.date() for ts in pd.bdate_range(start, end)]


def test_walk_forward_splits_embargo_coverage_and_fold_count():
    dates = _synthetic_trading_dates()
    pos_map = {d: i for i, d in enumerate(dates)}

    folds = list(walk_forward_splits(dates))

    # 3y (2022..2024, ~782 bdays) / 60d = 13 folds (~13)
    assert 12 <= len(folds) <= 14

    gap = settings.WF_GAP_DAYS
    covered_test_dates: list[date] = []

    for train_dates, test_dates in folds:
        assert train_dates and test_dates
        assert len(train_dates) <= settings.WF_TRAIN_WINDOW_DAYS

        # No overlap
        assert set(train_dates).isdisjoint(test_dates)

        # Embargo: max(train) + gap < min(test), and at least 1 trading-day embargo
        max_train_pos = pos_map[max(train_dates)]
        min_test_pos = pos_map[min(test_dates)]
        assert max_train_pos + gap < min_test_pos
        assert max_train_pos + 1 < min_test_pos
        assert max(train_dates) + timedelta(days=gap) < min(test_dates)

        covered_test_dates.extend(test_dates)

    expected_test_dates = [
        d
        for d in dates
        if date.fromisoformat(settings.WF_TEST_START) <= d <= date.fromisoformat(settings.WF_TEST_END)
    ]
    assert covered_test_dates == expected_test_dates


def test_run_walk_forward_attaches_fold_id_and_covers_test_rows():
    dates = _synthetic_trading_dates("2020-01-01", "2022-07-01")
    symbols = ["RELIANCE", "TCS"]
    rows = [
        {
            "symbol": sym,
            "trade_date": d,
            "f1": float(i),
            "target_ret_next": 0.01 * ((-1) ** i),
        }
        for sym in symbols
        for i, d in enumerate(dates)
    ]
    panel = pd.DataFrame(rows).set_index(["symbol", "trade_date"]).sort_index()

    seen_folds: list[tuple[date, date]] = []

    def dummy_fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
        train_max = max(train_df.index.get_level_values("trade_date"))
        test_min = min(test_df.index.get_level_values("trade_date"))
        assert train_max < test_min
        seen_folds.append((train_max, test_min))
        mean_val = float(train_df[feature_cols[0]].mean())
        return pd.Series(np.full(len(test_df), mean_val), index=test_df.index, name="pred")

    preds = run_walk_forward(
        panel,
        feature_cols=["f1"],
        fit_predict_fn=dummy_fit_predict,
        test_start="2022-01-01",
        test_end="2022-06-30",
        retrain_every=60,
        gap=1,
        train_window=250,
    )

    assert "fold_id" in preds.columns
    assert "pred" in preds.columns
    assert preds["fold_id"].nunique() == len(seen_folds)
    expected_rows = sum(1 for d in dates if date(2022, 1, 1) <= d <= date(2022, 6, 30)) * len(symbols)
    assert len(preds) == expected_rows
