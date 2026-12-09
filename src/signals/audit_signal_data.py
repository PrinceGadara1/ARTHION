"""
src/signals/audit_signal_data.py

Step 2.3-S0: Audit TimescaleDB tables needed for Step 2.3 trading signals & risk:
  (a) OHLCV per symbol per year: rows with a full SIGNAL_HORIZON_DAYS forward window,
      plus symbols with < RISK_MIN_HISTORY_DAYS (252) rows or 0 rows.
  (b) daily_sentiment coverage: first/last date and share of symbol-days covered per year.
  (c) fundamentals: min/max updated_at and whether P/E is point-in-time.
  (d) fii_dii_flows: row count if the table exists, else "not loaded yet".

Writes reports/signals/data_audit.md.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from config import settings
from src.database.postgres import connection_scope
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_AUDIT_REPORT = settings.PROJECT_ROOT / "reports" / "signals" / "data_audit.md"


def strip_ticker_suffix(ticker: str) -> str:
    """Normalize NSE/BSE ticker to bare DB symbol (e.g. 'RELIANCE.NS' -> 'RELIANCE')."""
    sym = str(ticker).strip().upper()
    if sym.endswith((".NS", ".BO")):
        return sym[:-3]
    return sym


def configured_universe() -> list[str]:
    """Return deduplicated bare symbols from settings.NIFTY_50_TICKERS."""
    seen: set[str] = set()
    universe: list[str] = []
    for ticker in settings.NIFTY_50_TICKERS:
        sym = strip_ticker_suffix(ticker)
        if sym and sym not in seen:
            seen.add(sym)
            universe.append(sym)
    return universe


def compute_forward_window_counts(
    ohlcv_df: pd.DataFrame,
    symbols: list[str],
    horizon_days: int = settings.SIGNAL_HORIZON_DAYS,
    min_history_days: int = settings.RISK_MIN_HISTORY_DAYS,
) -> dict[str, Any]:
    """
    Compute per-(symbol, year) counts of rows that have a full `horizon_days`
    forward trading-day window (without using shift(-h) labels), and identify
    symbols with 0 rows or fewer than `min_history_days` rows.
    """
    if ohlcv_df.empty:
        empty_per_year = pd.DataFrame(
            columns=["symbol", "year", "total_rows", "full_window_rows"]
        )
        empty_per_sym = pd.DataFrame(
            columns=["symbol", "total_rows", "full_window_rows", "first_date", "last_date"]
        )
        return {
            "ohlcv_dates": pd.DataFrame(columns=["symbol", "trade_date", "year"]),
            "per_symbol_year": empty_per_year,
            "per_symbol": empty_per_sym,
            "zero_row_symbols": list(symbols),
            "short_history_symbols": [],
        }

    df = ohlcv_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["trade_date"] = ts.dt.tz_convert("Asia/Kolkata").dt.date

    # Respect configured demerger/history starts (e.g. TMPV)
    for sym, start_str in settings.SYMBOL_HISTORY_START.items():
        start_d = pd.Timestamp(start_str).date()
        mask_drop = (df["symbol"] == sym.upper()) & (df["trade_date"] < start_d)
        if mask_drop.any():
            df = df.loc[~mask_drop].copy()

    df = df.sort_values(["symbol", "trade_date"], kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last").reset_index(drop=True)
    df["year"] = pd.to_datetime(df["trade_date"]).dt.year.astype(int)

    # A row at 0-based position i within a symbol's sorted trading days has a full
    # `horizon_days` forward window iff i < n - horizon_days.
    grp_sizes = df.groupby("symbol", sort=False)["trade_date"].transform("size").to_numpy()
    grp_pos = df.groupby("symbol", sort=False).cumcount().to_numpy()
    df["has_full_window"] = (grp_pos < (grp_sizes - horizon_days)).astype(int)

    per_symbol_year = (
        df.groupby(["symbol", "year"], sort=True)
        .agg(
            total_rows=("trade_date", "size"),
            full_window_rows=("has_full_window", "sum"),
        )
        .reset_index()
    )
    per_symbol_year["full_window_rows"] = per_symbol_year["full_window_rows"].astype(int)

    per_symbol = (
        df.groupby("symbol", sort=True)
        .agg(
            total_rows=("trade_date", "size"),
            full_window_rows=("has_full_window", "sum"),
            first_date=("trade_date", "min"),
            last_date=("trade_date", "max"),
        )
        .reset_index()
    )
    per_symbol["full_window_rows"] = per_symbol["full_window_rows"].astype(int)

    present_counts = dict(zip(per_symbol["symbol"], per_symbol["total_rows"]))
    zero_row_symbols = [sym for sym in symbols if present_counts.get(sym, 0) == 0]
    short_history_symbols = [
        (sym, int(present_counts[sym]))
        for sym in symbols
        if 0 < present_counts.get(sym, 0) < min_history_days
    ]

    return {
        "ohlcv_dates": df[["symbol", "trade_date", "year"]],
        "per_symbol_year": per_symbol_year,
        "per_symbol": per_symbol,
        "zero_row_symbols": zero_row_symbols,
        "short_history_symbols": short_history_symbols,
    }


def compute_sentiment_coverage(
    ohlcv_dates: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute daily_sentiment date bounds and per-year share of OHLCV symbol-days covered."""
    if sentiment_df.empty:
        if ohlcv_dates.empty:
            yearly = pd.DataFrame(
                columns=["year", "ohlcv_symbol_days", "sentiment_rows", "matched_symbol_days", "coverage_pct"]
            )
        else:
            yearly = (
                ohlcv_dates.groupby("year", sort=True)
                .size()
                .rename("ohlcv_symbol_days")
                .reset_index()
            )
            yearly["sentiment_rows"] = 0
            yearly["matched_symbol_days"] = 0
            yearly["coverage_pct"] = 0.0
        return {
            "total_rows": 0,
            "first_date": None,
            "last_date": None,
            "yearly": yearly,
        }

    sent = sentiment_df.copy()
    sent["symbol"] = sent["symbol"].astype(str).str.strip().str.upper()
    sent["trade_date"] = pd.to_datetime(sent["trade_date"]).dt.date
    sent = sent.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
    sent["year"] = pd.to_datetime(sent["trade_date"]).dt.year.astype(int)

    first_date: date = sent["trade_date"].min()
    last_date: date = sent["trade_date"].max()

    sent_by_year = (
        sent.groupby("year", sort=True)
        .size()
        .rename("sentiment_rows")
        .reset_index()
    )

    if ohlcv_dates.empty:
        yearly = sent_by_year.copy()
        yearly["ohlcv_symbol_days"] = 0
        yearly["matched_symbol_days"] = 0
        yearly["coverage_pct"] = 0.0
        return {
            "total_rows": int(len(sent)),
            "first_date": first_date,
            "last_date": last_date,
            "yearly": yearly[["year", "ohlcv_symbol_days", "sentiment_rows", "matched_symbol_days", "coverage_pct"]],
        }

    joined = ohlcv_dates.merge(
        sent[["symbol", "trade_date"]].assign(has_sent=1),
        on=["symbol", "trade_date"],
        how="left",
    )
    joined["has_sent"] = joined["has_sent"].fillna(0).astype(int)

    ohlcv_by_year = (
        joined.groupby("year", sort=True)
        .agg(
            ohlcv_symbol_days=("has_sent", "size"),
            matched_symbol_days=("has_sent", "sum"),
        )
        .reset_index()
    )

    yearly = ohlcv_by_year.merge(sent_by_year, on="year", how="outer").fillna(0)
    yearly["year"] = yearly["year"].astype(int)
    yearly["ohlcv_symbol_days"] = yearly["ohlcv_symbol_days"].astype(int)
    yearly["sentiment_rows"] = yearly["sentiment_rows"].astype(int)
    yearly["matched_symbol_days"] = yearly["matched_symbol_days"].astype(int)
    yearly["coverage_pct"] = np.where(
        yearly["ohlcv_symbol_days"] > 0,
        100.0 * yearly["matched_symbol_days"] / yearly["ohlcv_symbol_days"],
        0.0,
    )
    yearly = yearly.sort_values("year").reset_index(drop=True)

    return {
        "total_rows": int(len(sent)),
        "first_date": first_date,
        "last_date": last_date,
        "yearly": yearly,
    }


def _query_audit_inputs(conn: Connection, symbols: list[str]) -> dict[str, Any]:
    """Read all required audit datasets from TimescaleDB within one connection."""
    ohlcv_rows = conn.execute(
        text(
            """
            SELECT symbol, timestamp
            FROM ohlcv
            WHERE symbol = ANY(:symbols)
            ORDER BY symbol, timestamp
            """
        ),
        {"symbols": symbols},
    ).fetchall()
    ohlcv_df = (
        pd.DataFrame(ohlcv_rows, columns=["symbol", "timestamp"])
        if ohlcv_rows
        else pd.DataFrame(columns=["symbol", "timestamp"])
    )

    sent_rows = conn.execute(
        text(
            """
            SELECT symbol, trade_date, n_articles
            FROM daily_sentiment
            ORDER BY symbol, trade_date
            """
        )
    ).fetchall()
    sentiment_df = (
        pd.DataFrame(sent_rows, columns=["symbol", "trade_date", "n_articles"])
        if sent_rows
        else pd.DataFrame(columns=["symbol", "trade_date", "n_articles"])
    )

    fund_row = conn.execute(
        text(
            """
            SELECT COUNT(*) AS n_rows,
                   MIN(updated_at) AS min_updated_at,
                   MAX(updated_at) AS max_updated_at
            FROM fundamentals
            """
        )
    ).fetchone()
    fundamentals_info = {
        "n_rows": int(fund_row[0]) if fund_row is not None else 0,
        "min_updated_at": fund_row[1] if fund_row is not None else None,
        "max_updated_at": fund_row[2] if fund_row is not None else None,
    }

    regclass = conn.execute(text("SELECT to_regclass('public.fii_dii_flows')")).scalar()
    if regclass is None:
        fii_dii_info: dict[str, Any] = {
            "exists": False,
            "row_count": None,
            "status": "not loaded yet",
        }
    else:
        fii_count = conn.execute(text("SELECT COUNT(*) FROM fii_dii_flows")).scalar()
        fii_dii_info = {
            "exists": True,
            "row_count": int(fii_count or 0),
            "status": f"{int(fii_count or 0)} rows",
        }

    return {
        "ohlcv_df": ohlcv_df,
        "sentiment_df": sentiment_df,
        "fundamentals": fundamentals_info,
        "fii_dii": fii_dii_info,
    }


def render_audit_markdown(
    ohlcv_summary: dict[str, Any],
    sentiment_summary: dict[str, Any],
    fundamentals_info: dict[str, Any],
    fii_dii_info: dict[str, Any],
    horizon_days: int = settings.SIGNAL_HORIZON_DAYS,
    min_history_days: int = settings.RISK_MIN_HISTORY_DAYS,
) -> str:
    """Render the Step 2.3-S0 signal-data audit markdown report."""
    lines: list[str] = [
        "# Step 2.3-S0: Signal Data Audit",
        "",
        f"- **Horizon (`SIGNAL_HORIZON_DAYS`)**: {horizon_days} trading days",
        f"- **Minimum risk history (`RISK_MIN_HISTORY_DAYS`)**: {min_history_days} trading days",
        "",
        "## (a) OHLCV Forward-Window Availability (per symbol per year)",
        "",
    ]

    zero_syms: list[str] = ohlcv_summary["zero_row_symbols"]
    short_syms: list[tuple[str, int]] = ohlcv_summary["short_history_symbols"]

    lines.append(
        f"- **Symbols with 0 rows**: {', '.join(f'`{s}`' for s in zero_syms) if zero_syms else 'None'}"
    )
    if short_syms:
        short_str = ", ".join(f"`{s}` ({n} rows)" for s, n in short_syms)
        lines.append(f"- **Symbols with 1 to {min_history_days - 1} rows**: {short_str}")
    else:
        lines.append(f"- **Symbols with 1 to {min_history_days - 1} rows**: None")
    lines.append("")

    per_sym_year: pd.DataFrame = ohlcv_summary["per_symbol_year"]
    per_sym: pd.DataFrame = ohlcv_summary["per_symbol"]

    if per_sym_year.empty:
        lines.append("_No OHLCV rows found for configured NIFTY 50 symbols._")
    else:
        pivot = per_sym_year.pivot(
            index="symbol", columns="year", values="full_window_rows"
        ).fillna(0).astype(int)
        years = sorted(pivot.columns.tolist())
        totals_map = dict(zip(per_sym["symbol"], per_sym["full_window_rows"]))
        raw_map = dict(zip(per_sym["symbol"], per_sym["total_rows"]))

        header = "| Symbol | " + " | ".join(str(y) for y in years) + f" | Total Full-{horizon_days}d | Total Rows |"
        sep = "|---|" + "|".join("---:" for _ in years) + "|---:|---:|"
        lines.extend([header, sep])
        for sym in sorted(pivot.index.tolist()):
            year_vals = " | ".join(str(int(pivot.loc[sym, y])) for y in years)
            lines.append(
                f"| `{sym}` | {year_vals} | {int(totals_map.get(sym, 0))} | {int(raw_map.get(sym, 0))} |"
            )

    lines.extend(
        [
            "",
            "## (b) `daily_sentiment` Coverage",
            "",
            f"- **Total rows**: {sentiment_summary['total_rows']}",
            f"- **First date**: `{sentiment_summary['first_date']}`",
            f"- **Last date**: `{sentiment_summary['last_date']}`",
            "",
            "| Year | OHLCV Symbol-Days | Sentiment Rows | Matched Symbol-Days | Share Covered |",
            "|---:|---:|---:|---:|---:|",
        ]
    )

    yearly: pd.DataFrame = sentiment_summary["yearly"]
    if yearly.empty:
        lines.append("| (none) | 0 | 0 | 0 | 0.00% |")
    else:
        for _, row in yearly.iterrows():
            lines.append(
                f"| {int(row['year'])} | {int(row['ohlcv_symbol_days'])} | "
                f"{int(row['sentiment_rows'])} | {int(row['matched_symbol_days'])} | "
                f"{float(row['coverage_pct']):.2f}% |"
            )

    lines.extend(
        [
            "",
            "## (c) `fundamentals` Point-in-Time Check",
            "",
            f"- **Row count**: {fundamentals_info['n_rows']}",
            f"- **Min `updated_at`**: `{fundamentals_info['min_updated_at']}`",
            f"- **Max `updated_at`**: `{fundamentals_info['max_updated_at']}`",
            "- **Point-in-time status**: P/E is NOT point-in-time because `fundamentals` has primary key `(symbol)` and overwrites on conflict, retaining only the latest snapshot rather than historical valuations as of each past trade date.",
            "",
            "## (d) `fii_dii_flows` Table Status",
            "",
            f"- **Status**: {fii_dii_info['status']}",
        ]
    )

    return "\n".join(lines) + "\n"


def run_audit(output_path: Path = DEFAULT_AUDIT_REPORT) -> Path:
    """Query TimescaleDB, compute all audit metrics, and write data_audit.md."""
    symbols = configured_universe()
    with connection_scope() as conn:
        inputs = _query_audit_inputs(conn, symbols)

    ohlcv_summary = compute_forward_window_counts(
        inputs["ohlcv_df"],
        symbols=symbols,
        horizon_days=settings.SIGNAL_HORIZON_DAYS,
        min_history_days=settings.RISK_MIN_HISTORY_DAYS,
    )
    sentiment_summary = compute_sentiment_coverage(
        ohlcv_summary["ohlcv_dates"],
        inputs["sentiment_df"],
    )

    report_md = render_audit_markdown(
        ohlcv_summary=ohlcv_summary,
        sentiment_summary=sentiment_summary,
        fundamentals_info=inputs["fundamentals"],
        fii_dii_info=inputs["fii_dii"],
        horizon_days=settings.SIGNAL_HORIZON_DAYS,
        min_history_days=settings.RISK_MIN_HISTORY_DAYS,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_md, encoding="utf-8")
    logger.info("Wrote signal data audit report to %s", out)
    return out


def main() -> int:
    """CLI entry point with clean failure on unreachable database."""
    try:
        run_audit()
    except (SQLAlchemyError, OSError) as exc:
        detail = str(getattr(exc, "orig", exc)).splitlines()[0].strip()
        logger.error("database unreachable: %s", detail)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
