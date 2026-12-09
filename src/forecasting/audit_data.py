"""
src/forecasting/audit_data.py

Read-only TimescaleDB data audit for Step 2.2 time-series modelling.
Inspects OHLCV coverage, business-day gaps, missing values, extreme daily
returns, and daily_sentiment availability; writes reports/forecasting/data_audit.md.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from config import settings
from src.database import postgres
from src.database.data_store import DataStore
from src.quality.validators import find_reversal_glitches
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST_TZ = "Asia/Kolkata"
MAX_MISSING_BDAYS = 5
SUSPECT_RETURN_THRESHOLD = 0.20
BACKFILL_CUTOFF_DATE = date(2017, 6, 30)
DEFAULT_REPORT_PATH = settings.PROJECT_ROOT / "reports" / "forecasting" / "data_audit.md"


def strip_ticker_suffix(ticker: str) -> str:
    """Return bare uppercase NSE symbol without .NS / .BO suffix."""
    clean = ticker.strip().upper()
    if clean.endswith((".NS", ".BO")):
        return clean[:-3]
    return clean


def normalize_ohlcv_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert UTC timestamps to IST trade_date, coerce numeric columns, and sort.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["trade_date", "close", "volume"])

    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], utc=True)
        out["trade_date"] = ts.dt.tz_convert(IST_TZ).dt.date
    elif "trade_date" in out.columns:
        out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    else:
        raise ValueError("DataFrame must contain a 'timestamp' or 'trade_date' column")

    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce")
    out = out.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    return out


def detect_business_day_gaps(
    trade_dates: list[date] | pd.Series,
    max_missing_bdays: int = MAX_MISSING_BDAYS,
) -> list[dict[str, Any]]:
    """
    Detect consecutive trade_date pairs separated by more than max_missing_bdays
    missing weekdays strictly between them.
    """
    unique_dates = sorted({d for d in trade_dates if pd.notna(d)})
    if len(unique_dates) < 2:
        return []

    gaps: list[dict[str, Any]] = []
    for prev_d, curr_d in zip(unique_dates[:-1], unique_dates[1:]):
        missing_bdays = max(
            0, int(np.busday_count(prev_d.isoformat(), curr_d.isoformat())) - 1
        )
        if missing_bdays > max_missing_bdays:
            gaps.append(
                {
                    "start_date": prev_d,
                    "end_date": curr_d,
                    "missing_bdays": missing_bdays,
                }
            )
    return gaps


def detect_suspect_days(
    df: pd.DataFrame,
    threshold: float = SUSPECT_RETURN_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Detect rows where |close_t / close_{t-1} - 1| > threshold.
    """
    if df is None or df.empty or len(df) < 2:
        return []

    norm = normalize_ohlcv_dates(df)
    norm = norm.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    prev_close = norm["close"].shift(1)
    curr_close = norm["close"]
    valid = prev_close.notna() & curr_close.notna() & (prev_close != 0)
    daily_return = (curr_close - prev_close) / prev_close

    suspect_mask = valid & (daily_return.abs() > threshold)
    suspects: list[dict[str, Any]] = []
    for idx in norm.index[suspect_mask]:
        suspects.append(
            {
                "trade_date": norm.at[idx, "trade_date"],
                "prev_close": float(prev_close.at[idx]),
                "close": float(curr_close.at[idx]),
                "daily_return": float(daily_return.at[idx]),
            }
        )
    return suspects


def audit_symbol_ohlcv(
    symbol: str,
    df: pd.DataFrame,
    *,
    max_missing_bdays: int = MAX_MISSING_BDAYS,
    suspect_threshold: float = SUSPECT_RETURN_THRESHOLD,
    cutoff_date: date = BACKFILL_CUTOFF_DATE,
) -> dict[str, Any]:
    """
    Compute OHLCV quality metrics for a single symbol from an in-memory DataFrame.
    """
    if df is None or df.empty:
        return {
            "symbol": symbol,
            "rows": 0,
            "first_trade_date": None,
            "last_trade_date": None,
            "nan_close": 0,
            "nan_volume": 0,
            "gaps": [],
            "suspect_days": [],
            "reversal_glitches": [],
            "meets_cutoff": False,
        }

    norm = normalize_ohlcv_dates(df)
    valid_dates = [d for d in norm["trade_date"] if pd.notna(d)]
    first_date = min(valid_dates) if valid_dates else None
    last_date = max(valid_dates) if valid_dates else None
    glitches_df = find_reversal_glitches(norm)
    reversal_glitches = glitches_df.to_dict("records") if not glitches_df.empty else []

    return {
        "symbol": symbol,
        "rows": int(len(norm)),
        "first_trade_date": first_date,
        "last_trade_date": last_date,
        "nan_close": int(norm["close"].isna().sum()),
        "nan_volume": int(norm["volume"].isna().sum()),
        "gaps": detect_business_day_gaps(valid_dates, max_missing_bdays=max_missing_bdays),
        "suspect_days": detect_suspect_days(norm, threshold=suspect_threshold),
        "reversal_glitches": reversal_glitches,
        "meets_cutoff": first_date is not None and first_date <= cutoff_date,
    }


def evaluate_verdict(
    symbol_audits: list[dict[str, Any]],
    *,
    cutoff_date: date = BACKFILL_CUTOFF_DATE,
    min_coverage: float = settings.MIN_SYMBOL_COVERAGE,
) -> dict[str, Any]:
    """
    Determine whether enough symbols start on or before cutoff_date for walk-forward training.
    """
    total_symbols = len(symbol_audits)
    meeting_cutoff = sum(1 for item in symbol_audits if item.get("meets_cutoff"))
    coverage = (meeting_cutoff / total_symbols) if total_symbols > 0 else 0.0
    passed = total_symbols > 0 and coverage >= min_coverage
    return {
        "passed": passed,
        "meeting_cutoff": meeting_cutoff,
        "total_symbols": total_symbols,
        "coverage": coverage,
        "min_coverage": min_coverage,
        "cutoff_date": cutoff_date,
    }


def format_audit_report(
    symbol_audits: list[dict[str, Any]],
    sentiment_summary: dict[str, Any] | None,
    verdict: dict[str, Any],
    *,
    suspect_threshold: float = SUSPECT_RETURN_THRESHOLD,
    max_missing_bdays: int = MAX_MISSING_BDAYS,
) -> str:
    """
    Render the Markdown audit report ending with a single VERDICT line.
    """
    total_rows = sum(a["rows"] for a in symbol_audits)
    symbols_with_data = sum(1 for a in symbol_audits if a["rows"] > 0)
    total_gaps = sum(len(a["gaps"]) for a in symbol_audits)
    total_suspects = sum(len(a["suspect_days"]) for a in symbol_audits)
    total_glitches = sum(len(a.get("reversal_glitches", [])) for a in symbol_audits)

    lines: list[str] = [
        "# Step 2.2 Data Audit Report",
        "",
        "## Overview",
        f"- Symbols checked: {len(symbol_audits)} (with OHLCV rows: {symbols_with_data})",
        f"- Total OHLCV rows: {total_rows}",
        f"- Business-day gaps (> {max_missing_bdays} missing weekdays): {total_gaps}",
        f"- Suspect days (|daily return| > {suspect_threshold:.1%}): {total_suspects}",
        f"- Reversal glitches: {total_glitches}",
        "",
        "## Per-Symbol OHLCV Coverage",
        "| Symbol | Rows | First Date (IST) | Last Date (IST) | NaN Close | NaN Volume | Gaps >5 bd | Suspect Days | <= 2017-06-30 |",
        "|---|---:|---|---|---:|---:|---:|---:|---|",
    ]

    for a in symbol_audits:
        first_str = a["first_trade_date"].isoformat() if a["first_trade_date"] else "-"
        last_str = a["last_trade_date"].isoformat() if a["last_trade_date"] else "-"
        cutoff_str = "YES" if a["meets_cutoff"] else "NO"
        lines.append(
            f"| {a['symbol']} | {a['rows']} | {first_str} | {last_str} | "
            f"{a['nan_close']} | {a['nan_volume']} | {len(a['gaps'])} | "
            f"{len(a['suspect_days'])} | {cutoff_str} |"
        )

    lines.extend(["", f"## Business-Day Gaps (> {max_missing_bdays} Missing Weekdays)"])
    gap_rows = [
        (a["symbol"], g)
        for a in symbol_audits
        for g in a["gaps"]
    ]
    if gap_rows:
        lines.extend(
            [
                "| Symbol | Prev Trade Date | Next Trade Date | Missing Weekdays |",
                "|---|---|---|---:|",
            ]
        )
        for sym, gap in gap_rows:
            lines.append(
                f"| {sym} | {gap['start_date'].isoformat()} | "
                f"{gap['end_date'].isoformat()} | {gap['missing_bdays']} |"
            )
    else:
        lines.append("None detected.")

    lines.extend(["", f"## Suspect Days (|Daily Return| > {suspect_threshold:.1%})"])
    suspect_rows = [
        (a["symbol"], s)
        for a in symbol_audits
        for s in a["suspect_days"]
    ]
    if suspect_rows:
        lines.extend(
            [
                "| Symbol | Trade Date (IST) | Prev Close | Close | Daily Return |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for sym, s in suspect_rows:
            lines.append(
                f"| {sym} | {s['trade_date'].isoformat()} | "
                f"{s['prev_close']:.2f} | {s['close']:.2f} | {s['daily_return']:+.2%} |"
            )
    else:
        lines.append("None detected.")

    lines.extend(["", "## Reversal Glitches"])
    glitch_rows = [
        (a["symbol"], g)
        for a in symbol_audits
        for g in a.get("reversal_glitches", [])
    ]
    if glitch_rows:
        lines.extend(
            [
                "| Symbol | Trade Date (IST) | Prev Close | Close | Next Close | Return | Next Return | Net 2-Day Return |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sym, g in glitch_rows:
            td = g.get("trade_date")
            td_str = td.isoformat() if hasattr(td, "isoformat") else str(td)
            lines.append(
                f"| {sym} | {td_str} | {g['prev_close']:.2f} | {g['close']:.2f} | "
                f"{g['next_close']:.2f} | {g['ret']:+.2%} | {g['next_ret']:+.2%} | "
                f"{g['net_2d_ret']:+.2%} |"
            )
    else:
        lines.append("None detected.")

    lines.extend(["", "## Daily Sentiment Coverage (`daily_sentiment`)"])
    if sentiment_summary and sentiment_summary.get("exists"):
        min_d = sentiment_summary["min_date"].isoformat() if sentiment_summary["min_date"] else "-"
        max_d = sentiment_summary["max_date"].isoformat() if sentiment_summary["max_date"] else "-"
        lines.extend(
            [
                f"- Rows: {sentiment_summary['row_count']}",
                f"- Distinct dates: {sentiment_summary['distinct_dates']}",
                f"- Distinct symbols: {sentiment_summary['distinct_symbols']}",
                f"- Date range: {min_d} to {max_d}",
            ]
        )
    else:
        lines.append("Table `daily_sentiment` does not exist in TimescaleDB.")

    status = "PASS" if verdict["passed"] else "FAIL"
    cutoff_str = verdict["cutoff_date"].isoformat()
    lines.extend(
        [
            "",
            f"VERDICT: {status} — earliest date <= {cutoff_str} for "
            f"{verdict['meeting_cutoff']}/{verdict['total_symbols']} "
            f"({verdict['coverage']:.1%}) symbols (need >={verdict['min_coverage']:.0%} "
            "for a 2022 test start with a 1000-day train window).",
        ]
    )
    return "\n".join(lines) + "\n"


def audit_daily_sentiment() -> dict[str, Any]:
    """
    Check whether daily_sentiment exists in TimescaleDB and summarize its coverage.
    """
    with postgres.connection_scope() as conn:
        exists = bool(
            conn.execute(text("SELECT to_regclass('public.daily_sentiment') IS NOT NULL;")).scalar()
        )
        if not exists:
            logger.warning("Table 'daily_sentiment' does not exist; skipping sentiment audit.")
            return {"exists": False}

        row = conn.execute(
            text(
                """
                SELECT
                    MIN(trade_date) AS min_date,
                    MAX(trade_date) AS max_date,
                    COUNT(DISTINCT trade_date) AS distinct_dates,
                    COUNT(DISTINCT symbol) AS distinct_symbols,
                    COUNT(*) AS row_count
                FROM daily_sentiment;
                """
            )
        ).mappings().one()

    summary = {
        "exists": True,
        "min_date": row["min_date"],
        "max_date": row["max_date"],
        "distinct_dates": int(row["distinct_dates"] or 0),
        "distinct_symbols": int(row["distinct_symbols"] or 0),
        "row_count": int(row["row_count"] or 0),
    }
    logger.info(
        "daily_sentiment coverage: rows=%d, distinct_dates=%d, distinct_symbols=%d, range=%s..%s",
        summary["row_count"],
        summary["distinct_dates"],
        summary["distinct_symbols"],
        summary["min_date"],
        summary["max_date"],
    )
    return summary


def run_audit(
    output_path: Path = DEFAULT_REPORT_PATH,
    *,
    suspect_threshold: float = SUSPECT_RETURN_THRESHOLD,
    max_missing_bdays: int = MAX_MISSING_BDAYS,
) -> Path:
    """
    Execute read-only OHLCV and sentiment audits against TimescaleDB and write report.
    """
    bare_symbols = [strip_ticker_suffix(t) for t in settings.NIFTY_50_TICKERS]
    logger.info("Starting read-only data audit for %d NIFTY 50 symbols", len(bare_symbols))

    with DataStore() as store:
        ohlcv_df = store.get_ohlcv(bare_symbols)

    grouped = {
        str(sym): grp.reset_index(drop=True)
        for sym, grp in ohlcv_df.groupby("symbol", sort=False)
    } if not ohlcv_df.empty else {}

    symbol_audits: list[dict[str, Any]] = []
    for sym in bare_symbols:
        sym_df = grouped.get(sym, pd.DataFrame())
        audit = audit_symbol_ohlcv(
            sym,
            sym_df,
            max_missing_bdays=max_missing_bdays,
            suspect_threshold=suspect_threshold,
        )
        symbol_audits.append(audit)
        if audit["gaps"] or audit["suspect_days"] or audit["reversal_glitches"] or audit["nan_close"] or audit["nan_volume"]:
            logger.info(
                "%s: rows=%d, range=%s..%s, gaps=%d, suspect_days=%d, reversal_glitches=%d, nan_close=%d, nan_volume=%d",
                sym,
                audit["rows"],
                audit["first_trade_date"],
                audit["last_trade_date"],
                len(audit["gaps"]),
                len(audit["suspect_days"]),
                len(audit["reversal_glitches"]),
                audit["nan_close"],
                audit["nan_volume"],
            )

    sentiment_summary = audit_daily_sentiment()
    verdict = evaluate_verdict(symbol_audits)
    report_text = format_audit_report(
        symbol_audits,
        sentiment_summary,
        verdict,
        suspect_threshold=suspect_threshold,
        max_missing_bdays=max_missing_bdays,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")

    total_suspects = sum(len(a["suspect_days"]) for a in symbol_audits)
    total_glitches = sum(len(a["reversal_glitches"]) for a in symbol_audits)
    total_gaps = sum(len(a["gaps"]) for a in symbol_audits)
    logger.info(
        "Audit complete: %d suspect days, %d reversal glitches, %d gaps >%d bd, verdict=%s (%d/%d <= %s). Report: %s",
        total_suspects,
        total_glitches,
        total_gaps,
        max_missing_bdays,
        "PASS" if verdict["passed"] else "FAIL",
        verdict["meeting_cutoff"],
        verdict["total_symbols"],
        verdict["cutoff_date"].isoformat(),
        output_path,
    )
    return output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only TimescaleDB data audit for Step 2.2 time-series modelling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Output Markdown path (default: {DEFAULT_REPORT_PATH})",
    )
    parser.add_argument(
        "--suspect-threshold",
        type=float,
        default=SUSPECT_RETURN_THRESHOLD,
        help=f"Absolute daily return threshold for suspect days (default: {SUSPECT_RETURN_THRESHOLD})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        run_audit(
            output_path=args.output,
            suspect_threshold=args.suspect_threshold,
        )
        return 0
    except (SQLAlchemyError, OSError) as exc:
        logger.error("TimescaleDB connection error during data audit: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
