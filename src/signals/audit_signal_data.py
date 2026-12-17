"""
src/signals/audit_signal_data.py

Step 2.3-S0: Audit TimescaleDB tables needed for Step 2.3 trading signals & risk:
  (a) OHLCV per symbol per year: rows with a full SIGNAL_HORIZON_DAYS forward window,
      plus symbols with < RISK_MIN_HISTORY_DAYS (252) rows or 0 rows.
  (b) daily_sentiment coverage: first/last date and share of symbol-days covered per year.
  (c) fundamentals: min/max updated_at and whether P/E is point-in-time.
  (d) fii_dii_flows: row count if the table exists, else "not loaded yet".
  (e) fii_dii_flows coverage: min/max trade_date, rows per year, gaps > 5 trading days.
  (f) per-year count of non-NaN fii_net_5d and dii_net_5d feature rows via build_signal_features.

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
from src.forecasting.dataset import load_index
from src.signals.features_signal import build_signal_features
from src.utils.calendar import is_nse_trading_day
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


def compute_flows_coverage(
    flows_df: pd.DataFrame | None,
    max_gap_trading_days: int = 5,
) -> dict[str, Any]:
    """
    Compute fii_dii_flows min/max trade_date, rows per year (including 0-row gap years),
    and gaps strictly exceeding `max_gap_trading_days` NSE trading days.
    """
    empty_yearly = pd.DataFrame(columns=["year", "row_count"])
    if flows_df is None or flows_df.empty or "trade_date" not in flows_df.columns:
        return {
            "total_rows": 0,
            "min_date": None,
            "max_date": None,
            "yearly": empty_yearly,
            "gaps": [],
        }

    fl = flows_df.copy()
    fl["trade_date"] = pd.to_datetime(fl["trade_date"], errors="coerce").dt.date
    fl = fl[fl["trade_date"].notna()].sort_values("trade_date", kind="mergesort")
    fl = fl.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    if fl.empty:
        return {
            "total_rows": 0,
            "min_date": None,
            "max_date": None,
            "yearly": empty_yearly,
            "gaps": [],
        }

    min_date: date = fl["trade_date"].iloc[0]
    max_date: date = fl["trade_date"].iloc[-1]
    fl["year"] = pd.to_datetime(fl["trade_date"]).dt.year.astype(int)

    all_years = pd.DataFrame({"year": list(range(min_date.year, max_date.year + 1))})
    counts = fl.groupby("year", sort=True).size().rename("row_count").reset_index()
    yearly = all_years.merge(counts, on="year", how="left").fillna(0)
    yearly["year"] = yearly["year"].astype(int)
    yearly["row_count"] = yearly["row_count"].astype(int)

    dates = fl["trade_date"].tolist()
    gaps: list[dict[str, Any]] = []
    for i in range(1, len(dates)):
        d0, d1 = dates[i - 1], dates[i]
        if (d1 - d0).days <= max_gap_trading_days:
            continue
        bdays = pd.date_range(d0, d1, freq="B").date
        missing_td = [
            d for d in bdays if d0 < d < d1 and is_nse_trading_day(d.isoformat())
        ]
        if len(missing_td) > max_gap_trading_days:
            gaps.append(
                {
                    "prev_date": d0,
                    "next_date": d1,
                    "missing_trading_days": int(len(missing_td)),
                    "calendar_days": int((d1 - d0).days),
                }
            )

    return {
        "total_rows": int(len(fl)),
        "min_date": min_date,
        "max_date": max_date,
        "yearly": yearly,
        "gaps": gaps,
    }


def compute_flow_feature_coverage(
    ohlcv_df: pd.DataFrame,
    flows_df: pd.DataFrame | None,
    index_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Build the real 30-feature matrix via `build_signal_features` and count per-year
    non-NaN `fii_net_5d` and `dii_net_5d` rows.
    """
    cols = ["year", "feature_rows", "fii_net_5d_non_nan", "dii_net_5d_non_nan", "fii_pct", "dii_pct"]
    required_ohlcv = {"symbol", "open", "high", "low", "close", "volume"}
    if (
        ohlcv_df is None
        or ohlcv_df.empty
        or not required_ohlcv.issubset(ohlcv_df.columns)
        or ("timestamp" not in ohlcv_df.columns and "trade_date" not in ohlcv_df.columns)
    ):
        return {"total_feature_rows": 0, "yearly": pd.DataFrame(columns=cols)}

    panel = ohlcv_df.copy()
    panel["symbol"] = panel["symbol"].astype(str).str.strip().str.upper()
    if "trade_date" not in panel.columns:
        ts = pd.to_datetime(panel["timestamp"], utc=True)
        panel["trade_date"] = ts.dt.tz_convert("Asia/Kolkata").dt.date

    panel_cols = ["symbol", "trade_date", "open", "high", "low", "close", "volume"]
    if "vwap" in panel.columns:
        panel_cols.append("vwap")

    features = build_signal_features(
        panel[panel_cols],
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
    )
    if features.empty:
        return {"total_feature_rows": 0, "yearly": pd.DataFrame(columns=cols)}

    reset = features.reset_index()
    reset["year"] = pd.to_datetime(reset["trade_date"]).dt.year.astype(int)
    yearly = (
        reset.groupby("year", sort=True)
        .agg(
            feature_rows=("fii_net_5d", "size"),
            fii_net_5d_non_nan=("fii_net_5d", lambda s: int(s.notna().sum())),
            dii_net_5d_non_nan=("dii_net_5d", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    yearly["fii_pct"] = np.where(
        yearly["feature_rows"] > 0,
        100.0 * yearly["fii_net_5d_non_nan"] / yearly["feature_rows"],
        0.0,
    )
    yearly["dii_pct"] = np.where(
        yearly["feature_rows"] > 0,
        100.0 * yearly["dii_net_5d_non_nan"] / yearly["feature_rows"],
        0.0,
    )
    return {
        "total_feature_rows": int(len(reset)),
        "yearly": yearly,
    }


def _query_audit_inputs(conn: Connection, symbols: list[str]) -> dict[str, Any]:
    """Read all required audit datasets from TimescaleDB within one connection."""
    ohlcv_rows = conn.execute(
        text(
            """
            SELECT symbol, timestamp, open, high, low, close, volume
            FROM ohlcv
            WHERE symbol = ANY(:symbols)
            ORDER BY symbol, timestamp
            """
        ),
        {"symbols": symbols},
    ).fetchall()
    ohlcv_df = (
        pd.DataFrame(ohlcv_rows, columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        if ohlcv_rows
        else pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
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
        flows_df = pd.DataFrame(columns=["trade_date", "fii_net", "dii_net"])
    else:
        fii_rows = conn.execute(
            text(
                """
                SELECT trade_date, fii_net, dii_net
                FROM fii_dii_flows
                ORDER BY trade_date
                """
            )
        ).fetchall()
        flows_df = (
            pd.DataFrame(fii_rows, columns=["trade_date", "fii_net", "dii_net"])
            if fii_rows
            else pd.DataFrame(columns=["trade_date", "fii_net", "dii_net"])
        )
        fii_dii_info = {
            "exists": True,
            "row_count": int(len(flows_df)),
            "status": f"{int(len(flows_df))} rows",
        }

    return {
        "ohlcv_df": ohlcv_df,
        "sentiment_df": sentiment_df,
        "fundamentals": fundamentals_info,
        "fii_dii": fii_dii_info,
        "flows_df": flows_df,
    }


def render_audit_markdown(
    ohlcv_summary: dict[str, Any],
    sentiment_summary: dict[str, Any],
    fundamentals_info: dict[str, Any],
    fii_dii_info: dict[str, Any],
    horizon_days: int = settings.SIGNAL_HORIZON_DAYS,
    min_history_days: int = settings.RISK_MIN_HISTORY_DAYS,
    flows_summary: dict[str, Any] | None = None,
    flow_features_summary: dict[str, Any] | None = None,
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

    if flows_summary is not None:
        lines.extend(
            [
                "",
                "## (e) `fii_dii_flows` Coverage & Gaps",
                "",
                f"- **Total rows**: {flows_summary['total_rows']}",
                f"- **Min `trade_date`**: `{flows_summary['min_date']}`",
                f"- **Max `trade_date`**: `{flows_summary['max_date']}`",
                "",
                "| Year | Rows |",
                "|---:|---:|",
            ]
        )
        flows_yearly: pd.DataFrame = flows_summary["yearly"]
        if flows_yearly.empty:
            lines.append("| (none) | 0 |")
        else:
            for _, row in flows_yearly.iterrows():
                lines.append(f"| {int(row['year'])} | {int(row['row_count'])} |")

        gaps: list[dict[str, Any]] = flows_summary["gaps"]
        lines.extend(["", f"- **Gaps > 5 trading days**: {len(gaps)}"])
        if gaps:
            lines.extend(
                [
                    "",
                    "| Prev Date | Next Date | Missing Trading Days | Calendar Days |",
                    "|---|---|---:|---:|",
                ]
            )
            for g in gaps:
                lines.append(
                    f"| `{g['prev_date']}` | `{g['next_date']}` | {g['missing_trading_days']} | {g['calendar_days']} |"
                )

    if flow_features_summary is not None:
        lines.extend(
            [
                "",
                "## (f) `fii_net_5d` & `dii_net_5d` Feature Coverage (via `build_signal_features`)",
                "",
                f"- **Total feature rows (post tech warmup)**: {flow_features_summary['total_feature_rows']}",
                "",
                "| Year | Feature Rows | Non-NaN `fii_net_5d` | Non-NaN `dii_net_5d` | FII Coverage | DII Coverage |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        ff_yearly: pd.DataFrame = flow_features_summary["yearly"]
        if ff_yearly.empty:
            lines.append("| (none) | 0 | 0 | 0 | 0.00% | 0.00% |")
        else:
            for _, row in ff_yearly.iterrows():
                lines.append(
                    f"| {int(row['year'])} | {int(row['feature_rows'])} | "
                    f"{int(row['fii_net_5d_non_nan'])} | {int(row['dii_net_5d_non_nan'])} | "
                    f"{float(row['fii_pct']):.2f}% | {float(row['dii_pct']):.2f}% |"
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
    flows_df = inputs.get("flows_df")
    flows_summary = compute_flows_coverage(flows_df)
    try:
        index_df = load_index()
    except Exception as exc:
        logger.warning("load_index failed during audit; proceeding without index_df: %s", exc)
        index_df = None
    flow_features_summary = compute_flow_feature_coverage(
        inputs["ohlcv_df"],
        flows_df,
        index_df=index_df,
    )

    report_md = render_audit_markdown(
        ohlcv_summary=ohlcv_summary,
        sentiment_summary=sentiment_summary,
        fundamentals_info=inputs["fundamentals"],
        fii_dii_info=inputs["fii_dii"],
        horizon_days=settings.SIGNAL_HORIZON_DAYS,
        min_history_days=settings.RISK_MIN_HISTORY_DAYS,
        flows_summary=flows_summary,
        flow_features_summary=flow_features_summary,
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
