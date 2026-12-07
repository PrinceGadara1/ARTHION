"""
src/forecasting/dataset.py

Step 2.2-S3: Data-loading helpers for time-series forecasting.
Provides UTC-to-IST trade_date conversion, long panel loading via DataStore,
and NIFTY 50 benchmark index loading from data/processed/nifty50_index.csv.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from config import settings
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST_TZ = "Asia/Kolkata"
DEFAULT_INDEX_PATH = settings.PROCESSED_DATA_DIR / "nifty50_index.csv"


def strip_ticker_suffix(ticker: str) -> str:
    """Return bare uppercase NSE symbol without .NS / .BO suffix."""
    clean = ticker.strip().upper()
    if clean.endswith((".NS", ".BO")):
        return clean[:-3]
    return clean


def to_trade_date(ts: Any) -> date | pd.Series | pd.Index:
    """
    Convert UTC timestamp(s) to IST calendar trade_date(s).
    Supports scalar timestamps/strings as well as Series and DatetimeIndex.
    """
    if isinstance(ts, pd.DatetimeIndex):
        dt = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
        return pd.Index(dt.tz_convert(IST_TZ).date)

    if isinstance(ts, pd.Series):
        dt = pd.to_datetime(ts, utc=True)
        return dt.dt.tz_convert(IST_TZ).dt.date

    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.tz_convert(IST_TZ).date()


def load_panel(
    symbols: Iterable[str] | None = None,
    start: str | date | datetime | None = None,
    end: str | date | datetime | None = None,
    *,
    store: DataStore | None = None,
) -> pd.DataFrame:
    """
    Load daily OHLCV rows from TimescaleDB via DataStore.get_ohlcv and return
    a long DataFrame indexed by (symbol, trade_date) sorted ascending.
    """
    raw_symbols = list(symbols) if symbols is not None else list(settings.NIFTY_50_TICKERS)
    bare_symbols = [strip_ticker_suffix(s) for s in raw_symbols if str(s).strip()]

    cols = ["open", "high", "low", "close", "volume", "vwap"]
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    if not bare_symbols:
        return pd.DataFrame(columns=cols, index=empty_idx)

    own_store = store is None
    if own_store:
        store = DataStore()

    try:
        df = store.get_ohlcv(bare_symbols, start=start, end=end)
    finally:
        if own_store and store is not None:
            store.close()

    if df is None or df.empty:
        return pd.DataFrame(columns=cols, index=empty_idx)

    panel = df.copy()
    panel["symbol"] = panel["symbol"].astype(str).map(strip_ticker_suffix)
    panel["trade_date"] = to_trade_date(panel["timestamp"])
    for col in cols:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
        else:
            panel[col] = float("nan")

    panel = panel.sort_values(["symbol", "trade_date"], kind="mergesort")
    panel = panel.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
    panel = panel.set_index(["symbol", "trade_date"])[cols].sort_index()
    logger.info(
        "load_panel: loaded %d rows across %d symbols",
        len(panel),
        panel.index.get_level_values("symbol").nunique(),
    )
    return panel


def load_index(path: Path | str | None = None) -> pd.DataFrame:
    """
    Read NIFTY 50 index close prices from data/processed/nifty50_index.csv.
    Returns DataFrame with columns ['trade_date', 'close'] sorted by trade_date.
    """
    csv_path = Path(path) if path is not None else DEFAULT_INDEX_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"Index CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"trade_date", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Index CSV missing columns: {sorted(missing)}")

    out = df[["trade_date", "close"]].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["trade_date", "close"])
    out = out.sort_values("trade_date", kind="mergesort")
    out = out.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    return out
