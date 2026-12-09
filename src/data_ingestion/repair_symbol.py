"""
src/data_ingestion/repair_symbol.py

Dry-run-by-default repair tool for single-symbol OHLCV anomalies in TimescaleDB.
Re-downloads history from yfinance with the same adjust settings as
backfill_history (auto_adjust=False, interval=settings.HISTORY_INTERVAL),
compares closes against TimescaleDB (>1% diff), and checks fresh data for
one-day reversal glitches.

Usage:
    python -m src.data_ingestion.repair_symbol --symbol TECHM --start 2026-01-01
    python -m src.data_ingestion.repair_symbol --symbol TECHM --start 2026-01-01 --apply
    python -m src.data_ingestion.repair_symbol --symbol TECHM --start 2026-01-01 --drop-bad-days
    python -m src.data_ingestion.repair_symbol --symbol TECHM --start 2026-01-01 --drop-bad-days --apply
"""

from __future__ import annotations

import argparse
from datetime import date
import sys
import time
from typing import Any, Callable

import pandas as pd
from sqlalchemy import text
import yfinance as yf

from config import settings
from src.data_ingestion.backfill_history import (
    IST_TZ,
    OHLCV_COLUMNS,
    map_yfinance_to_ohlcv,
    strip_ticker_suffix,
)
from src.database.data_store import DataStore
from src.quality.validators import find_reversal_glitches
from src.utils.logger import get_logger

logger = get_logger(__name__)

DIFF_REL_THRESHOLD = 0.01


def resolve_symbols(symbol: str) -> tuple[str, str]:
    """Return (bare_db_symbol, yfinance_ticker) for an NSE symbol input."""
    raw = symbol.strip().upper()
    bare = strip_ticker_suffix(raw)
    if raw.endswith((".NS", ".BO")) or raw.startswith("^"):
        yf_ticker = raw
    else:
        yf_ticker = f"{bare}.NS"
    return bare, yf_ticker


def fetch_fresh_yfinance(ticker: str, start: str) -> pd.DataFrame | None:
    """
    Download daily OHLCV history from `start` via yfinance using the same
    adjust settings as backfill_history (auto_adjust=False, HISTORY_INTERVAL).
    """
    attempts = settings.DOWNLOAD_RETRY_ATTEMPTS
    delay = settings.DOWNLOAD_RETRY_DELAY_SECONDS

    for attempt in range(1, attempts + 1):
        try:
            logger.info(
                "Fetching %s from %s (interval=%s, auto_adjust=False, attempt %d/%d)",
                ticker,
                start,
                settings.HISTORY_INTERVAL,
                attempt,
                attempts,
            )
            raw = yf.Ticker(ticker).history(
                start=start,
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

    logger.error("%s: all %d attempts failed.", ticker, attempts)
    return None


def _with_ist_trade_date(df: pd.DataFrame, start_date: date) -> pd.DataFrame:
    """Normalize timestamp to UTC, add IST trade_date, and filter >= start_date."""
    if df is None or df.empty:
        out = pd.DataFrame(columns=[*OHLCV_COLUMNS, "trade_date"])
        return out

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["trade_date"] = out["timestamp"].dt.tz_convert(IST_TZ).dt.date
    out["close"] = pd.to_numeric(out["close"], errors="coerce").astype(float)
    out = out[out["trade_date"] >= start_date].copy()
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return out


def compute_close_diffs(
    db_df: pd.DataFrame,
    fresh_df: pd.DataFrame,
    rel_threshold: float = DIFF_REL_THRESHOLD,
) -> pd.DataFrame:
    """
    Compare DB close vs fresh yfinance close on matching IST trade_dates.
    Returns rows where |fresh_close - db_close| / |db_close| > rel_threshold.
    """
    cols = ["trade_date", "db_close", "fresh_close", "pct_diff"]
    if db_df.empty or fresh_df.empty:
        return pd.DataFrame(columns=cols)

    db_cmp = db_df.drop_duplicates(subset=["trade_date"], keep="last")[["trade_date", "close"]]
    fresh_cmp = fresh_df.drop_duplicates(subset=["trade_date"], keep="last")[["trade_date", "close"]]

    merged = db_cmp.merge(fresh_cmp, on="trade_date", how="inner", suffixes=("_db", "_fresh"))
    if merged.empty:
        return pd.DataFrame(columns=cols)

    db_close = merged["close_db"]
    fresh_close = merged["close_fresh"]
    valid = db_close.notna() & fresh_close.notna()
    nonzero_db = valid & (db_close != 0)

    pct_diff = pd.Series(float("nan"), index=merged.index, dtype=float)
    pct_diff.loc[nonzero_db] = (fresh_close.loc[nonzero_db] - db_close.loc[nonzero_db]) / db_close.loc[nonzero_db].abs()
    zero_changed = valid & (db_close == 0) & (fresh_close != 0)
    mask = (nonzero_db & (pct_diff.abs() > rel_threshold)) | zero_changed

    if not mask.any():
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(
        {
            "trade_date": merged.loc[mask, "trade_date"],
            "db_close": db_close.loc[mask].astype(float),
            "fresh_close": fresh_close.loc[mask].astype(float),
            "pct_diff": pct_diff.loc[mask].astype(float),
        }
    )
    return out.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def _delete_spike_rows(
    store: Any,
    bare_symbol: str,
    rows_to_delete: pd.DataFrame,
) -> int:
    """Delete ONLY the identified spike-day rows from TimescaleDB and log each row."""
    if rows_to_delete.empty:
        return 0

    if hasattr(store, "delete_ohlcv"):
        timestamps = [pd.Timestamp(ts).to_pydatetime() for ts in rows_to_delete["timestamp"]]
        deleted = int(store.delete_ohlcv(bare_symbol, timestamps))
        for row in rows_to_delete.itertuples(index=False):
            logger.info(
                "Deleted OHLCV spike row: symbol=%s trade_date=%s timestamp=%s close=%.4f",
                bare_symbol,
                row.trade_date,
                row.timestamp,
                float(row.close),
            )
        return deleted

    engine = getattr(store, "_engine", None)
    if engine is None:
        raise RuntimeError("DataStore has neither delete_ohlcv nor SQLAlchemy _engine")

    deleted_count = 0
    stmt = text("DELETE FROM ohlcv WHERE symbol = :symbol AND timestamp = :ts")
    with engine.begin() as conn:
        for row in rows_to_delete.itertuples(index=False):
            res = conn.execute(
                stmt,
                {
                    "symbol": bare_symbol,
                    "ts": pd.Timestamp(row.timestamp).to_pydatetime(),
                },
            )
            rc = int(res.rowcount or 0)
            deleted_count += rc
            logger.info(
                "Deleted OHLCV spike row: symbol=%s trade_date=%s timestamp=%s close=%.4f rows_affected=%d",
                bare_symbol,
                row.trade_date,
                row.timestamp,
                float(row.close),
                rc,
            )
    return deleted_count


def _format_report(
    *,
    bare_symbol: str,
    yf_ticker: str,
    start_date: date,
    apply: bool,
    drop_bad_days: bool,
    diffs_df: pd.DataFrame,
    fresh_glitches: pd.DataFrame,
    db_glitches: pd.DataFrame,
    rows_to_delete: pd.DataFrame,
    action_lines: list[str],
) -> str:
    mode = "APPLY" if apply else "DRY RUN"
    lines: list[str] = [
        f"=== OHLCV Repair Report: {bare_symbol} ({yf_ticker}) from {start_date.isoformat()} [{mode}] ===",
        "",
        "1) Close differences (>1% between fresh yfinance and DB):",
    ]
    if diffs_df.empty:
        lines.append("   no differences (>1% close diff).")
    else:
        lines.append("   Trade Date  |   DB Close | Fresh Close |   Diff %")
        lines.append("   ------------+------------+-------------+---------")
        for row in diffs_df.itertuples(index=False):
            diff_str = f"{row.pct_diff:+.2%}" if pd.notna(row.pct_diff) else "n/a"
            lines.append(
                f"   {row.trade_date.isoformat()} | {row.db_close:10.2f} | {row.fresh_close:11.2f} | {diff_str:>8}"
            )

    lines.extend(["", "2) Reversal glitches on FRESH yfinance data:"])
    if fresh_glitches.empty:
        lines.append("   None detected (fresh source is clean).")
    else:
        lines.append(f"   SOURCE IS BAD: {len(fresh_glitches)} reversal glitch(es) detected in fresh data!")
        lines.append("   Spike Date  | Prev Close | Spike Close | Next Close |   Ret % | Next Ret % | 2D Net %")
        lines.append("   ------------+------------+-------------+------------+---------+------------+---------")
        for row in fresh_glitches.itertuples(index=False):
            lines.append(
                f"   {row.trade_date.isoformat()} | {row.prev_close:10.2f} | {row.close:11.2f} | "
                f"{row.next_close:10.2f} | {row.ret:+6.2%} | {row.next_ret:+9.2%} | {row.net_2d_ret:+7.2%}"
            )

    if not db_glitches.empty:
        lines.extend(["", f"3) Reversal glitches currently in DB ({len(db_glitches)}):"])
        for row in db_glitches.itertuples(index=False):
            lines.append(
                f"   - {row.trade_date.isoformat()}: prev={row.prev_close:.2f}, "
                f"spike={row.close:.2f} ({row.ret:+.2%}), next={row.next_close:.2f} ({row.next_ret:+.2%})"
            )

    if drop_bad_days:
        lines.extend(["", "4) Spike-day deletion plan (--drop-bad-days):"])
        if rows_to_delete.empty:
            lines.append("   No matching spike-day rows in DB to delete.")
        else:
            verb = "Deleted" if apply else "WOULD delete"
            lines.append(f"   {verb} ONLY these {len(rows_to_delete)} spike day(s) (NOT the following reversal day):")
            for row in rows_to_delete.itertuples(index=False):
                lines.append(
                    f"   - {bare_symbol} {row.trade_date.isoformat()} "
                    f"(timestamp={row.timestamp}, close={float(row.close):.2f})"
                )

    lines.extend(["", "Result:"])
    lines.extend([f"   {line}" for line in action_lines])
    return "\n".join(lines)


def repair_symbol(
    symbol: str,
    start: str,
    *,
    apply: bool = False,
    drop_bad_days: bool = False,
    store: Any | None = None,
    fetch_fn: Callable[[str, str], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """
    Compare DB OHLCV for `symbol` from `start` against fresh yfinance data.
    Dry run by default (never writes unless apply=True).
    """
    bare_symbol, yf_ticker = resolve_symbols(symbol)
    start_date = date.fromisoformat(start)
    start_utc = pd.Timestamp(start_date.isoformat(), tz=IST_TZ).tz_convert("UTC").to_pydatetime()

    owns_store = store is None
    active_store = DataStore() if owns_store else store

    try:
        db_raw = active_store.get_ohlcv(bare_symbol, start=start_utc)
        db_df = _with_ist_trade_date(db_raw, start_date)

        downloader = fetch_fn or fetch_fresh_yfinance
        raw_fresh = downloader(yf_ticker, start_date.isoformat())
        if raw_fresh is None or raw_fresh.empty:
            msg = f"Failed to fetch fresh yfinance data for {yf_ticker} from {start_date.isoformat()}; no changes made."
            logger.error(msg)
            return {
                "symbol": bare_symbol,
                "yf_ticker": yf_ticker,
                "diffs": pd.DataFrame(),
                "fresh_glitches": pd.DataFrame(),
                "db_glitches": find_reversal_glitches(db_df),
                "would_delete": pd.DataFrame(),
                "upserted": 0,
                "deleted": 0,
                "refused": True,
                "report": msg,
                "exit_code": 1,
            }

        fresh_mapped = map_yfinance_to_ohlcv(raw_fresh, yf_ticker)
        fresh_df = _with_ist_trade_date(fresh_mapped, start_date)
        diffs_df = compute_close_diffs(db_df, fresh_df)
        fresh_glitches = find_reversal_glitches(fresh_df)
        db_glitches = find_reversal_glitches(db_df)

        fresh_dates = set(fresh_df["trade_date"]) if not fresh_df.empty else set()
        db_glitch_dates = set(db_glitches["trade_date"]) if not db_glitches.empty else set()
        fresh_glitch_dates = set(fresh_glitches["trade_date"]) if not fresh_glitches.empty else set()

        # Target ONLY spike days: if source is bad, delete fresh glitch dates (+ any
        # DB-only glitch dates absent from fresh); if source is clean, only DB-only
        # glitch dates absent from fresh cannot be repaired by upsert.
        if not fresh_glitches.empty:
            target_drop_dates = fresh_glitch_dates | (db_glitch_dates - fresh_dates)
        else:
            target_drop_dates = db_glitch_dates - fresh_dates

        rows_to_delete = (
            db_df[db_df["trade_date"].isin(target_drop_dates)].copy()
            if target_drop_dates and not db_df.empty
            else pd.DataFrame(columns=db_df.columns)
        )

        upserted_count = 0
        deleted_count = 0
        refused = False
        exit_code = 0
        action_lines: list[str] = []

        if not fresh_glitches.empty:
            logger.warning(
                "%s: fresh yfinance data still contains %d reversal glitch(es) — source is bad.",
                bare_symbol,
                len(fresh_glitches),
            )
            if not drop_bad_days:
                refused = True
                msg = (
                    f"Refusing to write for {bare_symbol}: fresh yfinance data still contains "
                    f"{len(fresh_glitches)} reversal glitch(es) (the source is bad). "
                    "Re-run with --drop-bad-days --apply to delete only the spike day(s)."
                )
                logger.warning(msg)
                action_lines.append(msg)
                if apply:
                    exit_code = 1
            elif not apply:
                action_lines.append(
                    f"Dry run (--drop-bad-days without --apply): would delete {len(rows_to_delete)} "
                    "spike-day row(s); deleted nothing."
                )
                logger.info(
                    "%s: dry-run --drop-bad-days would delete %d spike-day row(s); no DB writes performed.",
                    bare_symbol,
                    len(rows_to_delete),
                )
            else:
                deleted_count = _delete_spike_rows(active_store, bare_symbol, rows_to_delete)
                action_lines.append(
                    f"Source is bad; deleted {deleted_count} spike-day row(s) from DB."
                )
        else:
            # Fresh yfinance data is clean.
            diff_dates = set(diffs_df["trade_date"]) if not diffs_df.empty else set()
            if not apply:
                if diff_dates:
                    action_lines.append(
                        f"Dry run: would upsert {len(diff_dates)} differing row(s) for {bare_symbol}; wrote nothing."
                    )
                else:
                    action_lines.append(f"No differences for {bare_symbol}; wrote nothing.")
                if drop_bad_days:
                    action_lines.append(
                        f"Dry run (--drop-bad-days without --apply): would delete {len(rows_to_delete)} "
                        "DB-only spike-day row(s); deleted nothing."
                    )
                elif not rows_to_delete.empty:
                    action_lines.append(
                        f"Note: DB also has {len(rows_to_delete)} spike-day row(s) absent from yfinance; "
                        "pass --drop-bad-days --apply to remove them."
                    )
            else:
                if diff_dates:
                    to_upsert = fresh_df[fresh_df["trade_date"].isin(diff_dates)].copy()
                    db_ts_map = dict(zip(db_df["trade_date"], db_df["timestamp"]))
                    to_upsert["timestamp"] = pd.to_datetime(
                        to_upsert["trade_date"].map(db_ts_map), utc=True
                    )
                    diff_lookup = diffs_df.set_index("trade_date")
                    for row in to_upsert.itertuples(index=False):
                        d_info = diff_lookup.loc[row.trade_date]
                        pct_str = (
                            f"{float(d_info['pct_diff']):+.2%}"
                            if pd.notna(d_info["pct_diff"])
                            else "n/a"
                        )
                        logger.info(
                            "Upserting changed OHLCV row: symbol=%s trade_date=%s old_close=%.4f new_close=%.4f diff=%s",
                            bare_symbol,
                            row.trade_date,
                            float(d_info["db_close"]),
                            float(row.close),
                            pct_str,
                        )
                    upserted_count = int(active_store.upsert_ohlcv(to_upsert[OHLCV_COLUMNS]))
                    action_lines.append(
                        f"Upserted {upserted_count} changed row(s) via DataStore.upsert_ohlcv."
                    )
                else:
                    action_lines.append(f"No differences for {bare_symbol}; wrote nothing.")

                if drop_bad_days and not rows_to_delete.empty:
                    deleted_count = _delete_spike_rows(active_store, bare_symbol, rows_to_delete)
                    action_lines.append(
                        f"Deleted {deleted_count} DB-only spike-day row(s) not present in yfinance."
                    )
                elif not rows_to_delete.empty:
                    warn_msg = (
                        f"Warning: {len(rows_to_delete)} DB spike-day row(s) do not exist in fresh yfinance data; "
                        "re-run with --drop-bad-days --apply to delete them."
                    )
                    logger.warning(warn_msg)
                    action_lines.append(warn_msg)

        report_text = _format_report(
            bare_symbol=bare_symbol,
            yf_ticker=yf_ticker,
            start_date=start_date,
            apply=apply,
            drop_bad_days=drop_bad_days,
            diffs_df=diffs_df,
            fresh_glitches=fresh_glitches,
            db_glitches=db_glitches,
            rows_to_delete=rows_to_delete,
            action_lines=action_lines,
        )
        return {
            "symbol": bare_symbol,
            "yf_ticker": yf_ticker,
            "diffs": diffs_df,
            "fresh_glitches": fresh_glitches,
            "db_glitches": db_glitches,
            "would_delete": rows_to_delete,
            "upserted": upserted_count,
            "deleted": deleted_count,
            "refused": refused,
            "report": report_text,
            "exit_code": exit_code,
        }
    finally:
        if owns_store:
            active_store.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and repair OHLCV anomalies for a single symbol.",
    )
    parser.add_argument(
        "--symbol",
        required=True,
        help="NSE symbol (e.g. TECHM or TECHM.NS).",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date in YYYY-MM-DD format (e.g. 2026-01-01).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes to TimescaleDB (default is dry run).",
    )
    parser.add_argument(
        "--drop-bad-days",
        action="store_true",
        help="Delete only the spike days when source data still has glitches.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = repair_symbol(
        symbol=args.symbol,
        start=args.start,
        apply=args.apply,
        drop_bad_days=args.drop_bad_days,
    )
    return int(result["exit_code"])


if __name__ == "__main__":
    cli_args = _parse_args()
    summary = repair_symbol(
        symbol=cli_args.symbol,
        start=cli_args.start,
        apply=cli_args.apply,
        drop_bad_days=cli_args.drop_bad_days,
    )
    print(summary["report"])
    sys.exit(int(summary["exit_code"]))
