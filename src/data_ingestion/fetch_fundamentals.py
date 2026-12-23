"""
src/data_ingestion/fetch_fundamentals.py

Fetches fundamental metrics for every NIFTY 50 ticker from yfinance and
upserts them into the fundamentals table via DataStore.upsert_fundamentals.

Fields fetched from yfinance Ticker(...).info:
    trailingPE      → pe_ratio
    priceToBook     → pb_ratio
    marketCap       → market_cap
    returnOnEquity  → roe
    debtToEquity    → debt_equity
    revenueGrowth   → revenue_growth

Missing keys are stored as NULL — yfinance often omits metrics for Indian
tickers. Failures per-ticker are logged and skipped; they do NOT abort the
full run so the remaining 49 tickers are still attempted.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import yfinance as yf

from config.settings import NIFTY_50_TICKERS
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# yfinance field name → fundamentals table column
_FIELD_MAP: dict[str, str] = {
    "trailingPE":     "pe_ratio",
    "priceToBook":    "pb_ratio",
    "marketCap":      "market_cap",
    "returnOnEquity": "roe",
    "debtToEquity":   "debt_equity",
    "revenueGrowth":  "revenue_growth",
}

# Polite delay between successive yfinance HTTP calls (seconds).
# Keeps the scraper below Yahoo Finance's informal rate limits.
_INTER_TICKER_SLEEP_SECONDS: float = 1.2


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_suffix(ticker: str) -> str:
    """Return the NSE symbol without the '.NS' yfinance suffix."""
    return ticker.replace(".NS", "").replace(".BO", "").upper()


def _fetch_one(ticker_yf: str) -> dict[str, Any] | None:
    """
    Fetch .info for a single yfinance ticker and return a row dict ready for
    DataStore.upsert_fundamentals, or None on failure.

    Only keys present in _FIELD_MAP are extracted; absent keys become None.
    """
    try:
        info: dict[str, Any] = yf.Ticker(ticker_yf).info or {}
    except Exception as exc:
        logger.error("fetch_fundamentals: yfinance error for %s — %s", ticker_yf, exc)
        return None

    if not info:
        logger.warning("fetch_fundamentals: empty info for %s (delisted or 404?) — skipping", ticker_yf)
        return None

    symbol = _strip_suffix(ticker_yf)
    row: dict[str, Any] = {
        "symbol":     symbol,
        "updated_at": datetime.now(timezone.utc),
    }

    for yf_key, col_name in _FIELD_MAP.items():
        raw = info.get(yf_key)           # None when key is absent
        # Convert to plain Python float; leave None/non-finite as None (→ SQL NULL)
        if raw is not None:
            try:
                num = float(raw)
                raw = num if math.isfinite(num) else None
            except (TypeError, ValueError):
                logger.warning(
                    "fetch_fundamentals: could not convert %s=%r for %s — storing NULL",
                    yf_key, raw, symbol,
                )
                raw = None
        row[col_name] = raw

    if all(row[col_name] is None for col_name in _FIELD_MAP.values()):
        logger.warning(
            "fetch_fundamentals: all fields missing for %s — skipping",
            ticker_yf,
        )
        return None

    mcap = row.get("market_cap")
    if mcap is None or mcap <= 0:
        logger.warning(
            "fetch_fundamentals: missing/non-positive market_cap (%r) for %s — skipping",
            mcap,
            ticker_yf,
        )
        return None

    logger.info(
        "fetch_fundamentals: %s  pe=%.2f  pb=%.2f  mcap=%.0f  roe=%.4f  de=%.2f  rev_g=%.4f",
        symbol,
        row.get("pe_ratio") if row.get("pe_ratio") is not None else float("nan"),
        row.get("pb_ratio") if row.get("pb_ratio") is not None else float("nan"),
        row.get("market_cap") if row.get("market_cap") is not None else float("nan"),
        row.get("roe") if row.get("roe") is not None else float("nan"),
        row.get("debt_equity") if row.get("debt_equity") is not None else float("nan"),
        row.get("revenue_growth") if row.get("revenue_growth") is not None else float("nan"),
    )
    return row


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def fetch_and_store_fundamentals(
    tickers: list[str] | None = None,
    ds: DataStore | None = None,
    sleep_seconds: float = _INTER_TICKER_SLEEP_SECONDS,
) -> int:
    """
    Fetch fundamental metrics for *tickers* (defaults to all NIFTY 50) and
    upsert them into the fundamentals table via DataStore.

    Args:
        tickers:       List of yfinance-format tickers (e.g. "RELIANCE.NS").
                       Defaults to config.settings.NIFTY_50_TICKERS.
        ds:            Optional DataStore to reuse; a new one is created (and
                       closed) when not supplied.
        sleep_seconds: Pause between successive yfinance calls.

    Returns:
        Total number of rows upserted into the fundamentals table.
    """
    if tickers is None:
        tickers = NIFTY_50_TICKERS

    logger.info(
        "fetch_fundamentals: starting run for %d tickers (sleep=%.1fs between calls)",
        len(tickers),
        sleep_seconds,
    )

    rows: list[dict[str, Any]] = []
    failed: list[str] = []

    for i, ticker_yf in enumerate(tickers):
        row = _fetch_one(ticker_yf)
        if row is None:
            failed.append(ticker_yf)
        else:
            rows.append(row)

        # Sleep after every call except the last one
        if i < len(tickers) - 1:
            time.sleep(sleep_seconds)

    if failed:
        logger.warning(
            "fetch_fundamentals: %d ticker(s) failed and will be skipped: %s",
            len(failed),
            failed,
        )

    if not rows:
        logger.error("fetch_fundamentals: no data fetched — upsert skipped")
        return 0

    _own_ds = ds is None
    if _own_ds:
        ds = DataStore()

    try:
        upserted = ds.upsert_fundamentals(rows)
    finally:
        if _own_ds:
            ds.close()

    logger.info(
        "fetch_fundamentals: finished — %d/%d tickers upserted, %d failed",
        len(rows),
        len(tickers),
        len(failed),
    )
    return upserted
