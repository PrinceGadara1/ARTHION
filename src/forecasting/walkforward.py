"""
src/forecasting/walkforward.py

Step 2.2-S4: Pure-pandas chronological walk-forward splitter and runner.
Produces rolling training windows separated from each test block by an
embargo gap (WF_GAP_DAYS) so 1-step-ahead training labels never touch test closes.
"""

from __future__ import annotations

from datetime import date
import time
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import pandas as pd

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _to_date(val: str | date | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, pd.Timestamp):
        return val
    return pd.Timestamp(val).date()


def walk_forward_splits(
    dates: Iterable[str | date | pd.Timestamp],
    *,
    test_start: str | date = settings.WF_TEST_START,
    test_end: str | date = settings.WF_TEST_END,
    retrain_every: int = settings.WF_RETRAIN_EVERY_DAYS,
    gap: int = settings.WF_GAP_DAYS,
    train_window: int = settings.WF_TRAIN_WINDOW_DAYS,
) -> Iterator[tuple[list[date], list[date]]]:
    """
    Yield (train_dates, test_dates) pairs across [test_start, test_end].

    For each test block of up to *retrain_every* trading days starting at
    index ``t_start``, the rolling training window contains up to
    *train_window* trading days ending at ``t_start - gap - 1`` (so *gap*
    trading days sit strictly between ``max(train_dates)`` and ``min(test_dates)``).
    """
    if retrain_every <= 0:
        raise ValueError(f"retrain_every must be positive, got {retrain_every}")
    if train_window <= 0:
        raise ValueError(f"train_window must be positive, got {train_window}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")

    unique_dates = sorted({_to_date(d) for d in dates if pd.notna(d)})
    if not unique_dates:
        return

    start_d = _to_date(test_start)
    end_d = _to_date(test_end)
    test_positions = [i for i, d in enumerate(unique_dates) if start_d <= d <= end_d]
    if not test_positions:
        return

    first_test_pos = test_positions[0]
    last_test_pos = test_positions[-1]

    pos = first_test_pos
    while pos <= last_test_pos:
        block_end_pos = min(pos + retrain_every, last_test_pos + 1)
        test_block = unique_dates[pos:block_end_pos]

        train_end_excl = max(0, pos - gap)
        train_start_incl = max(0, train_end_excl - train_window)
        train_block = unique_dates[train_start_incl:train_end_excl]

        if not train_block:
            raise ValueError(
                f"Empty training window before test block starting {test_block[0]} "
                f"(pos={pos}, gap={gap})"
            )

        yield train_block, test_block
        pos = block_end_pos


def run_walk_forward(
    panel: pd.DataFrame,
    feature_cols: list[str],
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame, list[str]], pd.DataFrame | pd.Series | np.ndarray],
    *,
    test_start: str | date = settings.WF_TEST_START,
    test_end: str | date = settings.WF_TEST_END,
    retrain_every: int = settings.WF_RETRAIN_EVERY_DAYS,
    gap: int = settings.WF_GAP_DAYS,
    train_window: int = settings.WF_TRAIN_WINDOW_DAYS,
) -> pd.DataFrame:
    """
    Execute chronological walk-forward folds over *panel* and concatenate
    predictions with ``fold_id``.

    Expects *panel* indexed by (symbol, trade_date) or containing a 'trade_date'
    column. *fit_predict_fn* receives (train_df, test_df, feature_cols) and
    returns a DataFrame, Series, or 1D array aligned to test_df rows.
    """
    if panel is None or panel.empty:
        raise ValueError("panel is empty")

    if isinstance(panel.index, pd.MultiIndex) and "trade_date" in panel.index.names:
        panel_dates = [_to_date(d) for d in panel.index.get_level_values("trade_date")]
        date_series = pd.Series(panel_dates, index=panel.index)
    elif "trade_date" in panel.columns:
        panel_dates = [_to_date(d) for d in panel["trade_date"]]
        date_series = pd.Series(panel_dates, index=panel.index)
    else:
        raise ValueError("panel must have 'trade_date' in index or columns")

    fold_outputs: list[pd.DataFrame] = []
    splits = walk_forward_splits(
        panel_dates,
        test_start=test_start,
        test_end=test_end,
        retrain_every=retrain_every,
        gap=gap,
        train_window=train_window,
    )

    for fold_id, (train_dates, test_dates) in enumerate(splits):
        train_set = set(train_dates)
        test_set = set(test_dates)

        train_df = panel.loc[date_series.isin(train_set)].copy()
        test_df = panel.loc[date_series.isin(test_set)].copy()
        if train_df.empty or test_df.empty:
            continue

        t0 = time.perf_counter()
        raw_preds = fit_predict_fn(train_df, test_df, feature_cols)
        elapsed = time.perf_counter() - t0

        if isinstance(raw_preds, pd.DataFrame):
            fold_df = raw_preds.copy()
            if len(fold_df) != len(test_df):
                raise ValueError(
                    f"Fold {fold_id}: fit_predict_fn returned {len(fold_df)} rows, expected {len(test_df)}"
                )
            fold_df.index = test_df.index
        elif isinstance(raw_preds, pd.Series):
            if len(raw_preds) != len(test_df):
                raise ValueError(
                    f"Fold {fold_id}: fit_predict_fn returned {len(raw_preds)} rows, expected {len(test_df)}"
                )
            col_name = raw_preds.name if raw_preds.name else "pred"
            fold_df = pd.DataFrame({col_name: raw_preds.to_numpy()}, index=test_df.index)
        else:
            arr = np.asarray(raw_preds)
            if len(arr) != len(test_df):
                raise ValueError(
                    f"Fold {fold_id}: fit_predict_fn returned {len(arr)} rows, expected {len(test_df)}"
                )
            fold_df = pd.DataFrame({"pred": arr}, index=test_df.index)

        fold_df["fold_id"] = fold_id
        fold_outputs.append(fold_df)

        logger.info(
            "Fold %2d | train=%s..%s (%d dates, %d rows) | test=%s..%s (%d dates, %d rows) | %.2fs",
            fold_id,
            train_dates[0],
            train_dates[-1],
            len(train_dates),
            len(train_df),
            test_dates[0],
            test_dates[-1],
            len(test_dates),
            len(test_df),
            elapsed,
        )

    if not fold_outputs:
        raise ValueError("No walk-forward folds produced predictions")

    return pd.concat(fold_outputs, axis=0)
