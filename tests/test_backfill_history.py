"""
tests/test_backfill_history.py

Offline unit tests using synthetic DataFrames for Step 2.2-S1 backfill mapping.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from config import settings
from src.data_ingestion.backfill_history import (
    IST_TZ,
    OHLCV_COLUMNS,
    map_index_to_csv_df,
    map_yfinance_to_ohlcv,
)
from src.data_ingestion.ticker_matcher import extract_tickers


def _make_synthetic_yfinance_df() -> pd.DataFrame:
    """Create a synthetic yfinance-like DataFrame with IST midnight index and Adj Close."""
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-15 00:00:00", tz="Asia/Kolkata"),
            pd.Timestamp("2024-01-16 00:00:00", tz="Asia/Kolkata"),
        ],
        name="Date",
    )
    return pd.DataFrame(
        {
            "Open": [2500.0, 2520.0],
            "High": [2550.0, 2560.0],
            "Low": [2490.0, 2510.0],
            "Close": [2540.0, 2530.0],
            "Adj Close": [2400.0, 2390.0],
            "Volume": [1000000, 1200000],
            "Dividends": [0.0, 0.0],
            "Stock Splits": [0.0, 0.0],
        },
        index=idx,
    )


def test_map_yfinance_to_ohlcv_schema_utc_vwap_and_close_not_adj_close():
    raw = _make_synthetic_yfinance_df()

    mapped = map_yfinance_to_ohlcv(raw, "reliance.ns")

    assert list(mapped.columns) == OHLCV_COLUMNS
    assert list(mapped["symbol"]) == ["RELIANCE", "RELIANCE"]

    # UTC timestamp (IST midnight 2024-01-15 00:00+05:30 -> 2024-01-14 18:30+00:00)
    assert str(mapped["timestamp"].dt.tz) == "UTC"
    assert mapped.loc[0, "timestamp"] == pd.Timestamp("2024-01-14 18:30:00+00:00")

    # Uses Close (2540.0), NOT Adj Close (2400.0)
    assert list(mapped["close"]) == [2540.0, 2530.0]

    # vwap = (high + low + close) / 3
    expected_vwap_0 = (2550.0 + 2490.0 + 2540.0) / 3.0
    expected_vwap_1 = (2560.0 + 2510.0 + 2530.0) / 3.0
    assert np.isclose(mapped.loc[0, "vwap"], expected_vwap_0)
    assert np.isclose(mapped.loc[1, "vwap"], expected_vwap_1)

    assert list(mapped["volume"]) == [1000000, 1200000]


def test_map_yfinance_to_ohlcv_handles_multiindex_and_empty():
    raw = _make_synthetic_yfinance_df()
    raw.columns = pd.MultiIndex.from_tuples([(c, "TCS.NS") for c in raw.columns])

    mapped = map_yfinance_to_ohlcv(raw, "TCS.NS")
    assert list(mapped["symbol"]) == ["TCS", "TCS"]
    assert list(mapped["close"]) == [2540.0, 2530.0]

    empty_mapped = map_yfinance_to_ohlcv(pd.DataFrame(), "TCS.NS")
    assert empty_mapped.empty
    assert list(empty_mapped.columns) == OHLCV_COLUMNS


def test_map_index_to_csv_df_outputs_ist_trade_date_and_close():
    raw = _make_synthetic_yfinance_df()

    idx_df = map_index_to_csv_df(raw)

    assert list(idx_df.columns) == ["trade_date", "close"]
    assert list(idx_df["trade_date"]) == [date(2024, 1, 15), date(2024, 1, 16)]
    assert list(idx_df["close"]) == [2540.0, 2530.0]


def test_map_yfinance_to_ohlcv_honours_symbol_history_start():
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2025-10-13 00:00:00", tz="Asia/Kolkata"),
            pd.Timestamp("2025-10-14 00:00:00", tz="Asia/Kolkata"),
            pd.Timestamp("2025-10-15 00:00:00", tz="Asia/Kolkata"),
        ],
        name="Date",
    )
    raw = pd.DataFrame(
        {
            "Open": [679.0, 400.0, 403.0],
            "High": [680.0, 405.0, 404.0],
            "Low": [660.0, 392.0, 389.0],
            "Close": [660.75, 395.45, 390.85],
            "Adj Close": [655.31, 392.20, 387.63],
            "Volume": [1000000, 1200000, 1100000],
        },
        index=idx,
    )

    mapped = map_yfinance_to_ohlcv(raw, "TMPV.NS")
    ist_dates = list(mapped["timestamp"].dt.tz_convert(IST_TZ).dt.date)
    assert ist_dates == [date(2025, 10, 14), date(2025, 10, 15)]
    assert list(mapped["close"]) == [395.45, 390.85]


def test_tmpv_settings_and_ticker_matcher():
    assert "TMPV.NS" in settings.NIFTY_50_TICKERS
    assert "TATAMOTORS.NS" not in settings.NIFTY_50_TICKERS
    assert settings.NIFTY_50_SECTORS.get("TMPV") == "Automobile"
    assert "TATAMOTORS" not in settings.NIFTY_50_SECTORS
    assert settings.SYMBOL_HISTORY_START == {"TMPV": "2025-10-14"}

    assert extract_tickers("Tata Motors Passenger Vehicles shares rally") == ["TMPV"]
    assert extract_tickers("TMPV reports Q2 results") == ["TMPV"]
    assert extract_tickers("Tata Motors CV unit TMCV hits upper circuit") == ["TMPV"]
