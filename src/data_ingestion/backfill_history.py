"""
src/data_ingestion/backfill_history.py

Step 2.2-S1: Backfill multi-year (default 10y) daily OHLCV history for all
NIFTY 50 symbols into TimescaleDB via DataStore.upsert_ohlcv, and save the
NIFTY 50 benchmark index (^NSEI) series to data/processed/nifty50_index.csv.

Does NOT write to data/raw CSVs.

Run directly:
    python -m src.data_ingestion.backfill_history --dry-run
    python -m src.data_ingestion.backfill_history
"""

from __future__ import annotations

import argparse
from datetime import date
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

import pandas as pd
import yfinance as yf

from config import settings
from src.data_ingestion.download_nifty50 import _standardize_columns
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST_TZ = "Asia/Kolkata"
OHLCV_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]


def strip_ticker_suffix(ticker: str) -> str:
    """Return bare uppercase NSE symbol without .NS / .BO suffix."""
    clean = ticker.strip().upper()
    if clean.endswith((".NS", ".BO")):
        return clean[:-3]
    return clean


def filter_symbol_history_start(
    df: pd.DataFrame,
    start_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Drop rows earlier than settings.SYMBOL_HISTORY_START[symbol] (IST trade_date).
    Ensures demerged/renamed symbols never re-load pre-event history on backfill.
    """
    if df is None or df.empty:
        return df

    rules = getattr(settings, "SYMBOL_HISTORY_START", {}) if start_map is None else start_map
    if not rules:
        return df

    out = df
    ist_dates = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(IST_TZ).dt.date
    keep_mask = pd.Series(True, index=out.index)

    for sym, start_str in rules.items():
        clean_sym = strip_ticker_suffix(sym)
        cutoff = date.fromisoformat(start_str)
        drop_mask = (out["symbol"] == clean_sym) & (ist_dates < cutoff)
        dropped = int(drop_mask.sum())
        if dropped > 0:
            logger.info(
                "%s: dropped %d row(s) before SYMBOL_HISTORY_START=%s",
                clean_sym,
                dropped,
                cutoff.isoformat(),
            )
            keep_mask &= ~drop_mask

    if keep_mask.all():
        return out
    return out.loc[keep_mask].reset_index(drop=True)


def map_yfinance_to_ohlcv(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Standardize a raw yfinance DataFrame and map it to the TimescaleDB ohlcv
    schema identically to load_ohlcv_from_csv_dir:
      - bare uppercase symbol
      - tz-aware UTC timestamp
      - close = Close (split-adjusted, NOT Adj Close)
      - vwap = (high + low + close) / 3
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    std = _standardize_columns(raw_df)
    if std.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    symbol = strip_ticker_suffix(ticker)
    high = pd.to_numeric(std["high"], errors="coerce").astype(float)
    low = pd.to_numeric(std["low"], errors="coerce").astype(float)
    close = pd.to_numeric(std["close"], errors="coerce").astype(float)
    open_ = pd.to_numeric(std["open"], errors="coerce").astype(float)
    volume = pd.to_numeric(std["volume"], errors="coerce").astype("Int64")

    mapped = pd.DataFrame(
        {
            "symbol": [symbol] * len(std),
            "timestamp": pd.to_datetime(std["date"], utc=True),
            "open": open_.values,
            "high": high.values,
            "low": low.values,
            "close": close.values,
            "volume": volume.values,
            "vwap": ((high + low + close) / 3.0).values,
        }
    )
    mapped = filter_symbol_history_start(mapped)
    return mapped[OHLCV_COLUMNS]


def map_index_to_csv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize a raw yfinance index DataFrame into (trade_date, close)
    with IST trade_date.
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["trade_date", "close"])

    std = _standardize_columns(raw_df)
    ts_utc = pd.to_datetime(std["date"], utc=True)
    out = pd.DataFrame(
        {
            "trade_date": ts_utc.dt.tz_convert(IST_TZ).dt.date,
            "close": pd.to_numeric(std["close"], errors="coerce").astype(float),
        }
    )
    out = out.dropna(subset=["trade_date", "close"])
    out = out.drop_duplicates(subset=["trade_date"], keep="last")
    out = out.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    return out


def _read_existing_index_csv(csv_path: Path) -> pd.DataFrame:
    """Read an existing nifty50_index.csv into normalized (trade_date, close) rows."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=["trade_date", "close"])

    existing_raw = pd.read_csv(csv_path)
    if existing_raw.empty:
        return pd.DataFrame(columns=["trade_date", "close"])

    existing = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(existing_raw["trade_date"]).dt.date,
            "close": pd.to_numeric(existing_raw["close"], errors="coerce").astype(float),
        }
    )
    existing = existing.dropna(subset=["trade_date", "close"])
    existing = existing.drop_duplicates(subset=["trade_date"], keep="last")
    return existing.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def _merge_index_frames(new_df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Merge new index rows into existing CSV rows, keeping newest per trade_date."""
    existing_df = _read_existing_index_csv(csv_path)
    if existing_df.empty:
        merged = new_df.copy()
    else:
        merged = pd.concat([existing_df, new_df], ignore_index=True)

    merged = merged.drop_duplicates(subset=["trade_date"], keep="last")
    merged = merged.sort_values("trade_date", kind="mergesort").reset_index(drop=True)

    if len(merged) < len(existing_df):
        raise RuntimeError(
            f"Refusing to shorten {csv_path}: {len(existing_df)} -> {len(merged)} rows"
        )
    return merged


def _atomic_write_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Write DataFrame to csv_path atomically via a same-directory temp file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    mode = (csv_path.stat().st_mode & 0o777) if csv_path.exists() else 0o644
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        dir=str(csv_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            df.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, csv_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def refresh_index_csv(
    ds: str,
    period: str = "1mo",
    required_date: str | None = None,
    *,
    csv_path: Path | None = None,
    fetcher: Callable[[str, str], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """
    Fetch NIFTY_INDEX_TICKER for ``period``, merge into nifty50_index.csv
    (deduping on trade_date, keeping newest), require a bar for ``required_date``
    (default ``ds``), and write atomically. Never shortens existing history;
    leaves the file untouched and raises on fetch or validation failure.
    """
    req_ds = required_date or ds
    req_dt = date.fromisoformat(req_ds)
    index_ticker = settings.NIFTY_INDEX_TICKER
    target_path = csv_path or (settings.PROCESSED_DATA_DIR / "nifty50_index.csv")
    fetch_fn = fetcher or fetch_yfinance_history

    raw_index = fetch_fn(index_ticker, period=period)
    if raw_index is None:
        raise RuntimeError(f"Failed to fetch index history for {index_ticker} (period={period})")

    new_df = map_index_to_csv_df(raw_index)
    if new_df.empty:
        raise ValueError(f"Mapped index DataFrame is empty for {index_ticker} (period={period})")

    merged = _merge_index_frames(new_df, target_path)
    if req_dt not in set(merged["trade_date"]):
        raise ValueError(
            f"Index data for {index_ticker} missing required bar for {req_dt.isoformat()}"
        )

    _atomic_write_csv(merged, target_path)
    logger.info(
        "%-14s refreshed ds=%s required_date=%s rows=%5d range=%s..%s saved=%s",
        index_ticker,
        ds,
        req_ds,
        len(merged),
        merged["trade_date"].min(),
        merged["trade_date"].max(),
        target_path,
    )
    return {
        "ds": ds,
        "required_date": req_ds,
        "ticker": index_ticker,
        "rows": len(merged),
        "last_date": merged["trade_date"].max().isoformat(),
        "path": str(target_path),
    }


def fetch_yfinance_history(
    ticker: str,
    period: str = settings.BACKFILL_PERIOD,
) -> pd.DataFrame | None:
    """
    Download daily OHLCV history for one ticker via yfinance with retry/backoff
    matching download_nifty50.download_single_ticker.
    """
    attempts = settings.DOWNLOAD_RETRY_ATTEMPTS
    delay = settings.DOWNLOAD_RETRY_DELAY_SECONDS

    for attempt in range(1, attempts + 1):
        try:
            logger.info("Fetching %s (period=%s, attempt %d/%d)", ticker, period, attempt, attempts)
            raw = yf.Ticker(ticker).history(
                period=period,
                interval=settings.HISTORY_INTERVAL,
                auto_adjust=False,
            )
            if raw is None or raw.empty:
                raise ValueError("yfinance returned an empty DataFrame")
            return raw
        except Exception as exc:
            logger.warning("%s: attempt %d/%d failed — %s", ticker, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(delay)

    logger.error("%s: all %d attempts failed. Skipping.", ticker, attempts)
    return None


def backfill_all(
    *,
    period: str = settings.BACKFILL_PERIOD,
    dry_run: bool = False,
    tickers: list[str] | None = None,
    sleep_seconds: float = 1.0,
) -> dict[str, Any]:
    """
    Backfill OHLCV history for all NIFTY 50 tickers into TimescaleDB and save
    the NIFTY 50 index series to data/processed/nifty50_index.csv.
    """
    tickers = list(tickers or settings.NIFTY_50_TICKERS)
    start_ts = time.time()

    logger.info(
        "Starting backfill (period=%s, tickers=%d, dry_run=%s)",
        period,
        len(tickers),
        dry_run,
    )

    failed_tickers: list[str] = []
    total_fetched = 0
    total_upserted = 0
    succeeded_stocks = 0

    store: DataStore | None = None
    if not dry_run:
        store = DataStore()

    try:
        for idx, ticker in enumerate(tickers):
            raw = fetch_yfinance_history(ticker, period=period)
            if raw is None:
                failed_tickers.append(ticker)
            else:
                try:
                    mapped = map_yfinance_to_ohlcv(raw, ticker)
                    if mapped.empty:
                        raise ValueError("Mapped OHLCV DataFrame is empty")

                    ist_dates = mapped["timestamp"].dt.tz_convert(IST_TZ).dt.date
                    first_date = ist_dates.min()
                    last_date = ist_dates.max()
                    rows = len(mapped)

                    if dry_run:
                        upserted = 0
                    else:
                        assert store is not None
                        upserted = store.upsert_ohlcv(mapped)

                    total_fetched += rows
                    total_upserted += upserted
                    succeeded_stocks += 1
                    logger.info(
                        "%-14s rows=%5d  range=%s..%s  upserted=%5d%s",
                        strip_ticker_suffix(ticker),
                        rows,
                        first_date,
                        last_date,
                        upserted,
                        " (dry-run)" if dry_run else "",
                    )
                except Exception as exc:
                    logger.error("%s: mapping/upsert failed — %s", ticker, exc)
                    failed_tickers.append(ticker)

            if sleep_seconds > 0 and idx < len(tickers) - 1:
                time.sleep(sleep_seconds)

        # Fetch and save NIFTY benchmark index (merge so short --period never drops history)
        index_ticker = settings.NIFTY_INDEX_TICKER
        index_csv_path = settings.PROCESSED_DATA_DIR / "nifty50_index.csv"
        raw_index = fetch_yfinance_history(index_ticker, period=period)
        if raw_index is None:
            failed_tickers.append(index_ticker)
        else:
            try:
                index_df = map_index_to_csv_df(raw_index)
                if index_df.empty:
                    raise ValueError("Mapped index DataFrame is empty")
                merged_index = _merge_index_frames(index_df, index_csv_path)
                first_idx_d = merged_index["trade_date"].min()
                last_idx_d = merged_index["trade_date"].max()
                if not dry_run:
                    _atomic_write_csv(merged_index, index_csv_path)
                logger.info(
                    "%-14s rows=%5d  range=%s..%s  saved=%s",
                    index_ticker,
                    len(merged_index),
                    first_idx_d,
                    last_idx_d,
                    "skipped (dry-run)" if dry_run else str(index_csv_path),
                )
            except Exception as exc:
                logger.error("%s: index mapping/save failed — %s", index_ticker, exc)
                failed_tickers.append(index_ticker)
    finally:
        if store is not None:
            store.close()

    elapsed = time.time() - start_ts
    logger.info(
        "Backfill summary: elapsed=%.1fs | stocks_succeeded=%d/%d | rows_fetched=%d | rows_upserted=%d | dry_run=%s",
        elapsed,
        succeeded_stocks,
        len(tickers),
        total_fetched,
        total_upserted,
        dry_run,
    )
    if failed_tickers:
        logger.warning("Failed tickers (%d): %s", len(failed_tickers), failed_tickers)
    else:
        logger.info("Failed tickers: []")

    return {
        "succeeded_stocks": succeeded_stocks,
        "total_stocks": len(tickers),
        "total_fetched": total_fetched,
        "total_upserted": total_upserted,
        "failed_tickers": failed_tickers,
        "dry_run": dry_run,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill multi-year daily OHLCV history into TimescaleDB and save NIFTY index CSV.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=settings.BACKFILL_PERIOD,
        help=f"yfinance period string (default: {settings.BACKFILL_PERIOD})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Download and validate without writing to TimescaleDB or CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = backfill_all(period=args.period, dry_run=args.dry_run)
    return 1 if summary["failed_tickers"] else 0


if __name__ == "__main__":
    sys.exit(main())
