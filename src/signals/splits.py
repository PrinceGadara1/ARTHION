"""
src/signals/splits.py

Step 2.3-S3: Embargoed train/test splits and purged expanding-window CV folds.
Purges training rows whose `label_end_date` reaches into or past the test block's
first feature date so multi-day forward labels never overlap across a split boundary.
"""

from __future__ import annotations

from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _to_date(val: str | date | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, pd.Timestamp):
        return val
    return pd.Timestamp(val).date()


def _extract_date_series(meta_df: pd.DataFrame, col_name: str) -> pd.Series:
    """Extract normalized datetime.date Series from column or MultiIndex level."""
    if col_name in meta_df.columns:
        raw = meta_df[col_name]
    elif isinstance(meta_df.index, pd.MultiIndex) and col_name in meta_df.index.names:
        raw = pd.Series(meta_df.index.get_level_values(col_name), index=meta_df.index)
    elif meta_df.index.name == col_name:
        raw = pd.Series(meta_df.index, index=meta_df.index)
    else:
        raise ValueError(f"meta_df must have '{col_name}' in index or columns")

    return pd.to_datetime(raw).dt.date


def embargoed_split(
    meta_df: pd.DataFrame,
    train_end: str | date,
    test_start: str | date,
    test_end: str | date,
    *,
    embargo: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split `meta_df` into (train_df, test_df).

    Test rows satisfy `test_start <= trade_date <= test_end`.
    When `embargo=True` (default), a train row (`trade_date <= train_end`) is kept
    ONLY if its `label_end_date < first_test_date`, where `first_test_date` is the
    earliest feature date present in the test block (falling back to `test_start` if
    the test block is empty).

    Set `embargo=False` ONLY to demonstrate label-window leakage in break-it checks.
    """
    if meta_df is None or meta_df.empty:
        raise ValueError("meta_df is empty")

    trade_dates = _extract_date_series(meta_df, "trade_date")
    label_end_dates = _extract_date_series(meta_df, "label_end_date")

    train_end_d = _to_date(train_end)
    test_start_d = _to_date(test_start)
    test_end_d = _to_date(test_end)

    test_mask = (trade_dates >= test_start_d) & (trade_dates <= test_end_d)
    test_df = meta_df.loc[test_mask].copy()

    first_test_date = trade_dates.loc[test_mask].min() if test_mask.any() else test_start_d

    raw_train_mask = trade_dates <= train_end_d
    if embargo:
        purge_mask = label_end_dates < first_test_date
        train_mask = raw_train_mask & purge_mask
        n_purged = int((raw_train_mask & ~purge_mask).sum())
    else:
        train_mask = raw_train_mask
        n_purged = 0

    train_df = meta_df.loc[train_mask].copy()
    logger.info(
        "embargoed_split: train_end=%s test=[%s..%s] first_test=%s | train=%d (purged=%d) test=%d embargo=%s",
        train_end_d,
        test_start_d,
        test_end_d,
        first_test_date,
        len(train_df),
        n_purged,
        len(test_df),
        embargo,
    )
    return train_df, test_df


def purged_time_series_folds(
    dates: Iterable[str | date | pd.Timestamp],
    n_folds: int = settings.OPTUNA_N_FOLDS,
    embargo: int = settings.SIGNAL_GAP_DAYS,
) -> list[tuple[list[date], list[date]]]:
    """
    Return `(train_dates, val_dates)` expanding-window folds over sorted unique `dates`.

    Partitions `dates` into `n_folds + 1` chronological blocks. Fold `k` validates on
    block `k + 1` and trains on all earlier dates strictly purged by `embargo` trading
    days before the validation block starts (`train_end_excl = val_start_pos - embargo`),
    ensuring validation blocks are strictly later than their train block and non-overlapping.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if embargo < 0:
        raise ValueError(f"embargo must be >= 0, got {embargo}")

    unique_dates = sorted({_to_date(d) for d in dates if pd.notna(d)})
    if len(unique_dates) < n_folds + 1:
        raise ValueError(
            f"Need at least {n_folds + 1} unique dates for {n_folds} folds, got {len(unique_dates)}"
        )

    folds: list[tuple[list[date], list[date]]] = []
    chunks = np.array_split(np.arange(len(unique_dates)), n_folds + 1)
    for fold_idx in range(1, n_folds + 1):
        val_indices = chunks[fold_idx]
        if len(val_indices) == 0:
            continue
        val_start_pos = int(val_indices[0])
        train_end_excl = max(0, val_start_pos - embargo)
        train_dates = unique_dates[:train_end_excl]
        val_dates = [unique_dates[int(i)] for i in val_indices]

        if not train_dates:
            raise ValueError(
                f"Fold {fold_idx}: empty train window (val_start_pos={val_start_pos}, embargo={embargo})"
            )

        folds.append((train_dates, val_dates))
    return folds
