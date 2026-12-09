"""
src/signals/dataset_signal.py

Step 2.3-S4: Unified dataset builder for Step 2.3 signal modelling.
Loads OHLCV panel (with ~400 calendar days of warm-up before `start`),
NIFTY index, FII/DII flows (empty OK), and daily_sentiment (empty OK),
then aligns the 30 causal features with 5-day signal labels.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from src.database.data_store import DataStore
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.sentiment_features import load_daily_sentiment
from src.signals.features_signal import SIGNAL_FEATURE_COLUMNS, build_signal_features
from src.signals.labels import LABEL_COLUMNS, make_signal_labels
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
WARMUP_CALENDAR_DAYS = 400


def _to_date(val: str | date | datetime | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return pd.Timestamp(val).date()


def assemble_signal_dataset(
    panel: pd.DataFrame,
    index_df: pd.DataFrame | None,
    *,
    flows_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
    start: str | date | datetime | None = None,
    end: str | date | datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build aligned (X, meta) from already-loaded DataFrames.
    X has the 30 SIGNAL_FEATURE_COLUMNS; meta has fwd_ret_5d, label_end_date, signal_class.
    Both are MultiIndexed by (symbol, trade_date), sorted ascending, and clipped to [start, end].
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    if panel is None or panel.empty:
        return (
            pd.DataFrame(columns=SIGNAL_FEATURE_COLUMNS, index=empty_idx),
            pd.DataFrame(columns=LABEL_COLUMNS, index=empty_idx),
        )

    X_all = build_signal_features(
        panel=panel,
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
    )
    meta_all = make_signal_labels(panel=panel)

    common_idx = X_all.index.intersection(meta_all.index).sort_values()
    X = X_all.loc[common_idx, SIGNAL_FEATURE_COLUMNS].copy()
    meta = meta_all.loc[common_idx, LABEL_COLUMNS].copy()

    if len(common_idx) > 0:
        dates = common_idx.get_level_values("trade_date")
        mask = pd.Series(True, index=common_idx)
        if start is not None:
            start_d = _to_date(start)
            mask &= dates >= start_d
        if end is not None:
            end_d = _to_date(end)
            mask &= dates <= end_d
        X = X.loc[mask].copy()
        meta = meta.loc[mask].copy()

    logger.info(
        "assemble_signal_dataset: rows=%d cols=%d range=%s..%s",
        len(X),
        X.shape[1],
        X.index.get_level_values("trade_date").min() if len(X) else None,
        X.index.get_level_values("trade_date").max() if len(X) else None,
    )
    return X, meta


def load_signal_dataset(
    start: str | date | datetime | None = None,
    end: str | date | datetime | None = None,
    store: DataStore | None = None,
    *,
    symbols: Iterable[str] | None = None,
    index_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load panel (with ~400 calendar days before `start` for warm-up), NIFTY index,
    FII/DII flows (empty OK), and daily_sentiment (empty OK) from storage, then
    build and align (X, meta).
    """
    start_d = _to_date(start) if start is not None else None
    end_d = _to_date(end) if end is not None else None

    panel_start_utc: datetime | None = None
    if start_d is not None:
        warmup_d = start_d - timedelta(days=WARMUP_CALENDAR_DAYS)
        panel_start_utc = datetime(warmup_d.year, warmup_d.month, warmup_d.day, 0, 0, 0, tzinfo=_IST).astimezone(
            ZoneInfo("UTC")
        )

    panel_end_utc: datetime | None = None
    if end_d is not None:
        panel_end_utc = datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=_IST).astimezone(
            ZoneInfo("UTC")
        )

    own_store = store is None
    if own_store:
        store = DataStore()

    try:
        panel = load_panel(symbols=symbols, start=panel_start_utc, end=panel_end_utc, store=store)
        flows_df = store.get_fii_dii(end=end_d)
    finally:
        if own_store and store is not None:
            store.close()

    index_df = load_index(index_path)
    if end_d is not None and not index_df.empty:
        index_df = index_df.loc[index_df["trade_date"] <= end_d].copy()

    sentiment_df = load_daily_sentiment(end_date=end_d)

    return assemble_signal_dataset(
        panel=panel,
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
        start=start_d,
        end=end_d,
    )
