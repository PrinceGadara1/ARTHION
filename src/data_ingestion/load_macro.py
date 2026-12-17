"""
src/data_ingestion/load_macro.py

Step 2.4-S8: Backfill (10y) and incrementally load daily macro series
(SPX, INDIAVIX, USDINR, BRENT) from yfinance into TimescaleDB `macro_daily`.
Validates close > 0, no duplicate dates, and per-series 1-day jump limits
before storing. Never forward-fills missing dates at storage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, timedelta
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import yfinance as yf

from config import settings
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

MACRO_COLUMNS = ["series", "trade_date", "close"]


@dataclass
class MacroValidationResult:
    """Validation outcome for a macro series DataFrame."""

    ok: bool
    errors: list[str] = field(default_factory=list)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise ValueError("; ".join(self.errors))


def map_yfinance_to_macro(raw_df: pd.DataFrame, series: str) -> pd.DataFrame:
    """
    Standardize a raw yfinance DataFrame for one macro series into
    (series, trade_date, close) preserving the exchange session calendar date.
    Never forward-fills missing dates.
    """
    clean_series = series.strip().upper()
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=MACRO_COLUMNS)

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close_col = None
    for candidate in ("Close", "close"):
        if candidate in df.columns:
            close_col = candidate
            break
    if close_col is None:
        raise ValueError(f"{clean_series}: missing 'Close' column in yfinance output")

    if isinstance(df.index, pd.DatetimeIndex):
        # Exchange-localized index date preserves session calendar date across timezones.
        trade_dates = pd.Series(df.index.date, index=df.index)
    elif "Date" in df.columns:
        trade_dates = pd.to_datetime(df["Date"]).dt.date
    elif "trade_date" in df.columns:
        trade_dates = pd.to_datetime(df["trade_date"]).dt.date
    else:
        raise ValueError(f"{clean_series}: missing DatetimeIndex or Date column")

    out = pd.DataFrame(
        {
            "series": clean_series,
            "trade_date": trade_dates.values,
            "close": pd.to_numeric(df[close_col], errors="coerce").astype(float).values,
        }
    )
    out = out.dropna(subset=["trade_date", "close"])
    out = out.drop_duplicates(subset=["series", "trade_date"], keep="last")
    out = out.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    return out[MACRO_COLUMNS]


def validate_macro_series(
    df: pd.DataFrame,
    series: str,
    *,
    jump_limits: dict[str, float] | None = None,
    prev_close: float | None = None,
) -> MacroValidationResult:
    """
    Validate macro close > 0, no duplicate dates, and per-series 1-day jump limit.
    """
    clean_series = series.strip().upper()
    limits = jump_limits if jump_limits is not None else settings.MACRO_JUMP_LIMITS
    max_jump = float(limits.get(clean_series, 0.25))
    errors: list[str] = []

    if df is None or df.empty:
        return MacroValidationResult(ok=False, errors=[f"{clean_series}: empty DataFrame"])

    missing_cols = set(MACRO_COLUMNS) - set(df.columns)
    if missing_cols:
        return MacroValidationResult(
            ok=False,
            errors=[f"{clean_series}: missing columns {sorted(missing_cols)}"],
        )

    work = df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["close"] = pd.to_numeric(work["close"], errors="coerce").astype(float)

    if work["trade_date"].isna().any():
        errors.append(f"{clean_series}: contains null trade_date")

    if work["trade_date"].duplicated().any():
        dups = work.loc[work["trade_date"].duplicated(), "trade_date"].tolist()
        errors.append(f"{clean_series}: duplicate trade_dates found: {dups[:5]}")

    bad_close = (~np.isfinite(work["close"])) | (work["close"] <= 0.0)
    if bad_close.any():
        bad_dates = work.loc[bad_close, "trade_date"].tolist()
        errors.append(f"{clean_series}: non-positive or non-finite close on {bad_dates[:5]}")

    work = work.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    closes = work["close"]
    pct_chg = closes.pct_change().abs()

    if prev_close is not None and np.isfinite(prev_close) and prev_close > 0.0 and len(closes) > 0:
        first_jump = abs(float(closes.iloc[0]) / float(prev_close) - 1.0)
        if first_jump > max_jump:
            errors.append(
                f"{clean_series}: jump {first_jump:.2%} on {work['trade_date'].iloc[0]} "
                f"exceeds limit {max_jump:.0%} vs prior close"
            )

    jump_mask = pct_chg > max_jump
    if jump_mask.any():
        bad_rows = [
            f"{work['trade_date'].iloc[i]} ({pct_chg.iloc[i]:.2%})"
            for i in work.index[jump_mask]
        ]
        errors.append(
            f"{clean_series}: 1-day jump exceeds limit {max_jump:.0%} on {bad_rows[:5]}"
        )

    return MacroValidationResult(ok=len(errors) == 0, errors=errors)


def fetch_macro_history(
    yf_ticker: str,
    *,
    start: str | None = None,
    period: str = settings.BACKFILL_PERIOD,
) -> pd.DataFrame | None:
    """Download daily macro bars from yfinance with retry/backoff."""
    attempts = settings.DOWNLOAD_RETRY_ATTEMPTS
    delay = settings.DOWNLOAD_RETRY_DELAY_SECONDS

    for attempt in range(1, attempts + 1):
        try:
            logger.info(
                "Fetching macro %s (start=%s, period=%s, attempt %d/%d)",
                yf_ticker,
                start,
                period if start is None else "custom",
                attempt,
                attempts,
            )
            ticker_obj = yf.Ticker(yf_ticker)
            if start is not None:
                raw = ticker_obj.history(
                    start=start,
                    interval=settings.HISTORY_INTERVAL,
                    auto_adjust=False,
                )
            else:
                raw = ticker_obj.history(
                    period=period,
                    interval=settings.HISTORY_INTERVAL,
                    auto_adjust=False,
                )
            if raw is None or raw.empty:
                raise ValueError("yfinance returned an empty DataFrame")
            return raw
        except Exception as exc:
            logger.warning("%s: attempt %d/%d failed — %s", yf_ticker, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(delay)

    logger.error("%s: all %d attempts failed", yf_ticker, attempts)
    return None


def load_macro(
    *,
    since: str | None = None,
    period: str = settings.BACKFILL_PERIOD,
    dry_run: bool = False,
    store: Any | None = None,
    series_map: dict[str, str] | None = None,
    fetcher: Callable[..., pd.DataFrame | None] = fetch_macro_history,
) -> dict[str, Any]:
    """
    Backfill (10y) or incrementally load all macro series into TimescaleDB.
    """
    active_map = dict(series_map or settings.MACRO_SERIES_TICKERS)
    own_store = store is None and not dry_run
    active_store = store if store is not None else (None if dry_run else DataStore())

    succeeded: list[str] = []
    failed: list[str] = []
    total_upserted = 0
    rows_by_series: dict[str, int] = {}

    try:
        for series_name, yf_ticker in active_map.items():
            clean_series = series_name.strip().upper()
            fetch_start = since
            prev_close: float | None = None

            if active_store is not None and hasattr(active_store, "get_macro"):
                existing = active_store.get_macro(series=clean_series)
                if existing is not None and not existing.empty:
                    existing = existing.sort_values("trade_date", kind="mergesort")
                    if fetch_start is None:
                        max_d = pd.to_datetime(existing["trade_date"].max()).date()
                        # Overlap 7 calendar days for idempotent refresh + jump context.
                        fetch_start = (max_d - timedelta(days=7)).isoformat()
                    cutoff = date.fromisoformat(fetch_start)
                    prior_rows = existing[
                        pd.to_datetime(existing["trade_date"]).dt.date < cutoff
                    ]
                    if not prior_rows.empty:
                        prev_close = float(prior_rows["close"].iloc[-1])

            raw = fetcher(yf_ticker, start=fetch_start, period=period)
            if raw is None:
                failed.append(clean_series)
                continue

            try:
                mapped = map_yfinance_to_macro(raw, clean_series)
                validation = validate_macro_series(
                    mapped,
                    clean_series,
                    prev_close=prev_close,
                )
                validation.raise_if_failed()

                if dry_run or active_store is None:
                    written = 0
                else:
                    written = active_store.upsert_macro(mapped)

                succeeded.append(clean_series)
                rows_by_series[clean_series] = len(mapped)
                total_upserted += written
                logger.info(
                    "load_macro %-9s rows=%5d range=%s..%s upserted=%5d%s",
                    clean_series,
                    len(mapped),
                    mapped["trade_date"].min(),
                    mapped["trade_date"].max(),
                    written,
                    " (dry-run)" if dry_run else "",
                )
            except Exception as exc:
                logger.error("load_macro %s failed: %s", clean_series, exc)
                failed.append(clean_series)
    finally:
        if own_store and active_store is not None and hasattr(active_store, "close"):
            active_store.close()

    return {
        "succeeded_series": succeeded,
        "failed_series": failed,
        "total_upserted": total_upserted,
        "rows_by_series": rows_by_series,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None, prog: str = "python -m src.data_ingestion.load_macro") -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Load macro series (SPX, INDIAVIX, USDINR, BRENT) into macro_daily.",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Optional incremental start date YYYY-MM-DD (default: auto-detect backfill vs incremental).",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=settings.BACKFILL_PERIOD,
        help=f"Backfill period when macro_daily is empty (default: {settings.BACKFILL_PERIOD}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and validate without writing to TimescaleDB.",
    )
    args = parser.parse_args(argv)
    summary = load_macro(since=args.since, period=args.period, dry_run=args.dry_run)
    logger.info("load_macro summary: %s", summary)
    return 1 if summary["failed_series"] else 0


if __name__ == "__main__":
    sys.exit(main())
