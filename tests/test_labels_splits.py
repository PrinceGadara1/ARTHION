"""
tests/test_labels_splits.py

Offline synthetic tests for Step 2.3-S3 signal labels and purged/embargoed splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.labels import count_jump_windows, make_signal_labels
from src.signals.splits import embargoed_split, purged_time_series_folds


def _make_panel(closes_by_sym: dict[str, list[float]], start: str = "2023-01-02") -> pd.DataFrame:
    rows: list[dict] = []
    for sym, closes in closes_by_sym.items():
        dates = [d.date() for d in pd.bdate_range(start, periods=len(closes))]
        for d, c in zip(dates, closes):
            rows.append({"symbol": sym, "trade_date": d, "close": float(c), "volume": 1000.0})
    return pd.DataFrame(rows)


def test_label_boundaries_tail_drop_and_label_end_date() -> None:
    # Horizon=5:
    # row 0 (100.0) -> row 5 (102.0): exact +2.0% -> HOLD (1)
    # row 1 (100.0) -> row 6 (98.0): exact -2.0% -> HOLD (1)
    # row 2 (100.0) -> row 7 (102.5): +2.5% -> BUY (2)
    # row 3 (100.0) -> row 8 (97.5): -2.5% -> SELL (0)
    # row 4 (123.45) -> row 9 (123.45 * 1.02): exact +2.0% with float price -> HOLD (1)
    closes = [100.0, 100.0, 100.0, 100.0, 123.45, 102.0, 98.0, 102.5, 97.5, 123.45 * 1.02]
    panel = _make_panel({"AAA": closes})
    dates = sorted(panel["trade_date"].unique())

    labels = make_signal_labels(panel, horizon=5, thr=0.02)

    # Last 5 rows have no full 5-day forward window and must be dropped.
    assert len(labels) == len(closes) - 5
    for dropped_date in dates[-5:]:
        assert ("AAA", dropped_date) not in labels.index

    assert labels.loc[("AAA", dates[0]), "signal_class"] == 1
    assert labels.loc[("AAA", dates[1]), "signal_class"] == 1
    assert labels.loc[("AAA", dates[2]), "signal_class"] == 2
    assert labels.loc[("AAA", dates[3]), "signal_class"] == 0
    assert labels.loc[("AAA", dates[4]), "signal_class"] == 1

    # label_end_date must equal the trade date of the close at t + 5.
    assert labels.loc[("AAA", dates[0]), "label_end_date"] == dates[5]
    assert labels.loc[("AAA", dates[4]), "label_end_date"] == dates[9]
    assert labels.loc[("AAA", dates[2]), "fwd_ret_5d"] == pytest.approx(0.025)


def test_jump_windows_are_kept_and_counted() -> None:
    # A +25% daily jump on day 4 affects forward windows starting at days 0, 1, 2, 3.
    closes = [100.0, 100.0, 100.0, 100.0, 125.0, 125.0, 125.0, 125.0, 125.0, 125.0, 125.0]
    panel = _make_panel({"AAA": closes})
    labels = make_signal_labels(panel, horizon=5, thr=0.02)

    assert len(labels) == len(closes) - 5
    assert count_jump_windows(panel, labels, horizon=5) == 4


def test_embargoed_split_purges_overlapping_labels_and_naive_leaks() -> None:
    n_days = 60
    closes = np.linspace(100.0, 130.0, n_days).tolist()
    panel = _make_panel({"AAA": closes, "BBB": closes}, start="2023-01-02")
    labels = make_signal_labels(panel, horizon=5, thr=0.02)

    all_dates = sorted(labels.index.get_level_values("trade_date").unique())
    train_end = all_dates[29]
    test_start = all_dates[30]
    test_end = all_dates[-1]

    train_df, test_df = embargoed_split(labels, train_end=train_end, test_start=test_start, test_end=test_end)
    first_test_date = test_df.index.get_level_values("trade_date").min()
    assert first_test_date == test_start

    # Purged train must have zero rows whose label_end_date >= first_test_date.
    assert (train_df["label_end_date"] < first_test_date).all()

    # Naive split (embargo disabled) must have > 0 leaking rows (5 per symbol = 10).
    naive_train_df, _ = embargoed_split(
        labels,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        embargo=False,
    )
    leaking_count = int((naive_train_df["label_end_date"] >= first_test_date).sum())
    assert leaking_count == 10


def test_purged_time_series_folds_chronological_and_naive_leaks() -> None:
    n_days = 120
    closes = np.linspace(100.0, 150.0, n_days).tolist()
    panel = _make_panel({"AAA": closes}, start="2021-01-01")
    labels = make_signal_labels(panel, horizon=5, thr=0.02)
    dates = sorted(labels.index.get_level_values("trade_date").unique())

    folds = purged_time_series_folds(dates, n_folds=3, embargo=5)
    assert len(folds) == 3

    prev_train_len = 0
    prev_val_end = None
    for train_dates, val_dates in folds:
        assert max(train_dates) < min(val_dates)
        assert len(train_dates) > prev_train_len
        prev_train_len = len(train_dates)

        if prev_val_end is not None:
            assert min(val_dates) > prev_val_end
        prev_val_end = max(val_dates)

        train_meta = labels.loc[labels.index.get_level_values("trade_date").isin(train_dates)]
        assert (train_meta["label_end_date"] < min(val_dates)).all()

    # Naive folds with embargo=0 must show > 0 leaking rows.
    naive_folds = purged_time_series_folds(dates, n_folds=3, embargo=0)
    total_leaks = 0
    for train_dates, val_dates in naive_folds:
        train_meta = labels.loc[labels.index.get_level_values("trade_date").isin(train_dates)]
        total_leaks += int((train_meta["label_end_date"] >= min(val_dates)).sum())
    assert total_leaks > 0
