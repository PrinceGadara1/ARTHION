"""
tests/test_backfill_history.py

Offline unit tests using synthetic DataFrames for Step 2.2-S1 backfill mapping.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.data_ingestion.backfill_history import (
    IST_TZ,
    OHLCV_COLUMNS,
    backfill_all,
    map_index_to_csv_df,
    map_yfinance_to_ohlcv,
    refresh_index_csv,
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


def _make_raw_index_df(dates_and_closes: list[tuple[str, float]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(
        [pd.Timestamp(f"{d} 00:00:00", tz="Asia/Kolkata") for d, _ in dates_and_closes],
        name="Date",
    )
    closes = [c for _, c in dates_and_closes]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Adj Close": closes,
            "Volume": [0] * len(closes),
        },
        index=idx,
    )


def test_refresh_index_csv_merges_keeps_old_rows_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "nifty50_index.csv"
    pd.DataFrame(
        [
            {"trade_date": "2026-11-02", "close": 24000.0},
            {"trade_date": "2026-11-03", "close": 24100.0},
            {"trade_date": "2026-11-04", "close": 24200.0},
        ]
    ).to_csv(csv_path, index=False)

    def fake_fetcher(ticker: str, period: str = "1mo") -> pd.DataFrame:
        assert ticker == settings.NIFTY_INDEX_TICKER
        assert period == "1mo"
        return _make_raw_index_df([("2026-11-04", 24250.0), ("2026-11-05", 24300.0)])

    monkeypatch.setattr("src.data_ingestion.backfill_history.fetch_yfinance_history", fake_fetcher)

    res1 = refresh_index_csv("2026-11-05", csv_path=csv_path)
    assert res1["rows"] == 4
    first_bytes = csv_path.read_text(encoding="utf-8")

    got = pd.read_csv(csv_path)
    assert list(got["trade_date"]) == ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]
    assert list(got["close"]) == [24000.0, 24100.0, 24250.0, 24300.0]

    res2 = refresh_index_csv("2026-11-05", csv_path=csv_path)
    assert res2["rows"] == 4
    assert csv_path.read_text(encoding="utf-8") == first_bytes


def test_refresh_index_csv_failure_and_missing_bar_leave_file_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "nifty50_index.csv"
    pd.DataFrame(
        [
            {"trade_date": "2026-11-02", "close": 24000.0},
            {"trade_date": "2026-11-03", "close": 24100.0},
        ]
    ).to_csv(csv_path, index=False)
    before = csv_path.read_text(encoding="utf-8")

    monkeypatch.setattr(
        "src.data_ingestion.backfill_history.fetch_yfinance_history",
        lambda _ticker, period="1mo": None,
    )
    with pytest.raises(RuntimeError, match="Failed to fetch"):
        refresh_index_csv("2026-11-03", csv_path=csv_path)
    assert csv_path.read_text(encoding="utf-8") == before

    monkeypatch.setattr(
        "src.data_ingestion.backfill_history.fetch_yfinance_history",
        lambda _ticker, period="1mo": _make_raw_index_df([("2026-11-03", 24150.0)]),
    )
    with pytest.raises(ValueError, match="missing required bar"):
        refresh_index_csv("2026-11-04", csv_path=csv_path)
    assert csv_path.read_text(encoding="utf-8") == before


def test_backfill_all_short_period_merges_existing_index_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "PROCESSED_DATA_DIR", tmp_path)
    csv_path = tmp_path / "nifty50_index.csv"
    pd.DataFrame(
        [
            {"trade_date": "2026-10-01", "close": 23500.0},
            {"trade_date": "2026-10-02", "close": 23600.0},
        ]
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(settings, "NIFTY_50_TICKERS", [])
    monkeypatch.setattr(
        "src.data_ingestion.backfill_history.fetch_yfinance_history",
        lambda _ticker, period="5d": _make_raw_index_df([("2026-11-05", 24300.0)]),
    )

    summary = backfill_all(period="5d", dry_run=True, tickers=[], sleep_seconds=0)
    assert summary["failed_tickers"] == []
    assert len(pd.read_csv(csv_path)) == 2

    summary = backfill_all(period="5d", dry_run=False, tickers=[], sleep_seconds=0)
    assert summary["failed_tickers"] == []
    got = pd.read_csv(csv_path)
    assert list(got["trade_date"]) == ["2026-10-01", "2026-10-02", "2026-11-05"]
    assert list(got["close"]) == [23500.0, 23600.0, 24300.0]
