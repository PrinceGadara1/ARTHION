"""
src/quality/scan_history.py

Task F1: Read-only full-history data integrity scan for the TimescaleDB `ohlcv` table.
Never writes to the database or repairs rows.

Checks every symbol in `ohlcv` across its full history for:
  - |daily return| > 25% (flagged as `reversal_glitch` if undone within 2 trading days,
    `reversal_glitch_recovery` if the immediate recovery bar of a glitch, else
    `candidate_real_event`)
  - close <= 0
  - close outside [low, high]
  - high < low
  - zero-volume runs >= 3 consecutive trading rows
  - calendar gaps > 7 days
  - duplicate IST trade dates

For TECHM and ONGC only, also prints the 10 largest |daily returns| in the last
252 rows (date, close) and recomputes 30d realised volatility and 252d beta after
dropping the single worst day.

Writes `reports/signals/ohlcv_scan.md` and prints a short console summary.

Usage:
    python -m src.quality.scan_history
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from config import settings
from src.database.postgres import connection_scope
from src.forecasting.dataset import load_index
from src.signals.risk import beta_252d, realised_vol_30d
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SCAN_REPORT = settings.PROJECT_ROOT / "reports" / "signals" / "ohlcv_scan.md"

RETURN_THRESHOLD = 0.25
REVERSAL_TOL = 0.05
REVERSAL_MAX_DAYS = 2
MIN_ZERO_VOL_RUN = 3
MAX_CALENDAR_GAP_DAYS = 7
OUTLIER_SYMBOLS = ("TECHM", "ONGC")
OUTLIER_WINDOW_ROWS = 252
OUTLIER_TOP_N = 10


def _prepare_symbol_frame(symbol_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normalize timestamps to IST `trade_date` and numeric OHLCV columns.
    Returns (all_rows_sorted, dedup_rows_sorted).
    """
    work = symbol_df.copy()
    if "timestamp" in work.columns:
        ts = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
        work["_sort_ts"] = ts
        work["trade_date"] = ts.dt.tz_convert("Asia/Kolkata").dt.date
    elif "trade_date" in work.columns:
        work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce").dt.date
        work["_sort_ts"] = pd.to_datetime(work["trade_date"], errors="coerce")
    else:
        raise ValueError("Input OHLCV DataFrame must contain 'timestamp' or 'trade_date'")

    work = work[work["trade_date"].notna()].copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce").astype(float)
        else:
            work[col] = np.nan

    work = work.sort_values("_sort_ts", kind="mergesort").reset_index(drop=True)
    dedup = work.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    return work, dedup


def scan_symbol_ohlcv(
    symbol: str,
    symbol_df: pd.DataFrame,
    *,
    ret_threshold: float = RETURN_THRESHOLD,
    reversal_tol: float = REVERSAL_TOL,
    reversal_max_days: int = REVERSAL_MAX_DAYS,
    min_zero_vol_run: int = MIN_ZERO_VOL_RUN,
    max_calendar_gap_days: int = MAX_CALENDAR_GAP_DAYS,
) -> dict[str, Any]:
    """Run all 7 integrity checks on a single symbol's full OHLCV history."""
    work, dedup = _prepare_symbol_frame(symbol_df)

    # 1. Duplicate IST trade dates (before deduplication)
    dup_mask = work.duplicated(subset=["trade_date"], keep=False)
    dup_dates = sorted(work.loc[dup_mask, "trade_date"].unique().tolist())
    dup_extra_rows = int(work.duplicated(subset=["trade_date"], keep="last").sum())

    # 2-4. Bar-level OHLC anomalies (on all rows)
    close_non_pos = work[work["close"].notna() & (work["close"] <= 0.0)]
    high_lt_low = work[
        work["high"].notna() & work["low"].notna() & (work["high"] < work["low"])
    ]
    close_outside_hl = work[
        work["close"].notna()
        & work["high"].notna()
        & work["low"].notna()
        & ((work["close"] < work["low"]) | (work["close"] > work["high"]))
    ]

    # 5. Zero-volume runs >= min_zero_vol_run (on sorted deduplicated trading bars)
    zero_vol_runs: list[dict[str, Any]] = []
    if not dedup.empty:
        is_zero = (dedup["volume"].fillna(-1.0) == 0.0).to_numpy()
        run_start: int | None = None
        for idx, flag in enumerate(is_zero):
            if flag and run_start is None:
                run_start = idx
            elif not flag and run_start is not None:
                run_len = idx - run_start
                if run_len >= min_zero_vol_run:
                    zero_vol_runs.append(
                        {
                            "symbol": symbol,
                            "start_date": dedup.loc[run_start, "trade_date"],
                            "end_date": dedup.loc[idx - 1, "trade_date"],
                            "length": int(run_len),
                        }
                    )
                run_start = None
        if run_start is not None:
            run_len = len(is_zero) - run_start
            if run_len >= min_zero_vol_run:
                zero_vol_runs.append(
                    {
                        "symbol": symbol,
                        "start_date": dedup.loc[run_start, "trade_date"],
                        "end_date": dedup.loc[len(is_zero) - 1, "trade_date"],
                        "length": int(run_len),
                    }
                )

    # 6. Calendar gaps > max_calendar_gap_days (between consecutive unique trade_dates)
    calendar_gaps: list[dict[str, Any]] = []
    if len(dedup) >= 2:
        dates = dedup["trade_date"].tolist()
        for i in range(1, len(dates)):
            gap_days = (dates[i] - dates[i - 1]).days
            if gap_days > max_calendar_gap_days:
                calendar_gaps.append(
                    {
                        "symbol": symbol,
                        "prev_date": dates[i - 1],
                        "next_date": dates[i],
                        "calendar_days": int(gap_days),
                    }
                )

    # 7. |daily return| > ret_threshold (reversal glitch if undone within 2 days, else real)
    big_returns: list[dict[str, Any]] = []
    if len(dedup) >= 2:
        closes = dedup["close"].to_numpy(dtype=float)
        dates = dedup["trade_date"].tolist()
        n_rows = len(dedup)
        glitch_indices: set[int] = set()
        recovery_indices: set[int] = set()

        # First pass: identify spike days undone within `reversal_max_days` trading bars
        for i in range(1, n_rows):
            prev_c = closes[i - 1]
            curr_c = closes[i]
            if not (np.isfinite(prev_c) and np.isfinite(curr_c) and prev_c > 0 and curr_c > 0):
                continue
            ret_i = (curr_c / prev_c) - 1.0
            if abs(ret_i) <= ret_threshold:
                continue

            for offset in range(1, reversal_max_days + 1):
                j = i + offset
                if j >= n_rows:
                    break
                later_c = closes[j]
                if np.isfinite(later_c) and later_c > 0:
                    net_ret = (later_c / prev_c) - 1.0
                    if abs(net_ret) <= reversal_tol:
                        glitch_indices.add(i)
                        recovery_indices.add(j)
                        break

        for i in range(1, n_rows):
            prev_c = closes[i - 1]
            curr_c = closes[i]
            if not (np.isfinite(prev_c) and np.isfinite(curr_c) and prev_c > 0 and curr_c > 0):
                continue
            ret_i = (curr_c / prev_c) - 1.0
            if abs(ret_i) <= ret_threshold:
                continue

            if i in glitch_indices:
                classification = "reversal_glitch"
            elif i in recovery_indices:
                classification = "reversal_glitch_recovery"
            else:
                classification = "candidate_real_event"

            next_c = closes[i + 1] if (i + 1) < n_rows else float("nan")
            next_ret = (
                (next_c / curr_c) - 1.0
                if np.isfinite(next_c) and next_c > 0
                else float("nan")
            )
            big_returns.append(
                {
                    "symbol": symbol,
                    "trade_date": dates[i],
                    "prev_close": float(prev_c),
                    "close": float(curr_c),
                    "next_close": float(next_c) if np.isfinite(next_c) else np.nan,
                    "ret": float(ret_i),
                    "next_ret": float(next_ret) if np.isfinite(next_ret) else np.nan,
                    "classification": classification,
                }
            )

    n_glitches = sum(1 for r in big_returns if r["classification"] == "reversal_glitch")
    n_recovery = sum(1 for r in big_returns if r["classification"] == "reversal_glitch_recovery")
    n_real = sum(1 for r in big_returns if r["classification"] == "candidate_real_event")

    summary = {
        "symbol": symbol,
        "rows": int(len(work)),
        "unique_dates": int(len(dedup)),
        "first_date": dedup["trade_date"].iloc[0] if not dedup.empty else None,
        "last_date": dedup["trade_date"].iloc[-1] if not dedup.empty else None,
        "big_ret_total": len(big_returns),
        "reversal_glitches": n_glitches,
        "reversal_recoveries": n_recovery,
        "candidate_real_events": n_real,
        "close_lte_zero": int(len(close_non_pos)),
        "close_outside_hl": int(len(close_outside_hl)),
        "high_lt_low": int(len(high_lt_low)),
        "zero_vol_runs_gte3": len(zero_vol_runs),
        "calendar_gaps_gt7": len(calendar_gaps),
        "duplicate_date_rows": dup_extra_rows,
    }

    return {
        "summary": summary,
        "big_returns": big_returns,
        "close_non_pos": close_non_pos[["trade_date", "close"]].to_dict("records"),
        "close_outside_hl": close_outside_hl[["trade_date", "low", "close", "high"]].to_dict("records"),
        "high_lt_low": high_lt_low[["trade_date", "low", "high"]].to_dict("records"),
        "zero_vol_runs": zero_vol_runs,
        "calendar_gaps": calendar_gaps,
        "duplicate_dates": dup_dates,
    }


def scan_all_ohlcv(
    ohlcv_df: pd.DataFrame,
    *,
    ret_threshold: float = RETURN_THRESHOLD,
    reversal_tol: float = REVERSAL_TOL,
    reversal_max_days: int = REVERSAL_MAX_DAYS,
    min_zero_vol_run: int = MIN_ZERO_VOL_RUN,
    max_calendar_gap_days: int = MAX_CALENDAR_GAP_DAYS,
) -> dict[str, Any]:
    """Scan every symbol present in `ohlcv_df` across its full history."""
    if ohlcv_df is None or ohlcv_df.empty:
        return {
            "summary_df": pd.DataFrame(),
            "big_returns_df": pd.DataFrame(),
            "per_symbol": {},
        }

    df = ohlcv_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    per_symbol: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    big_return_rows: list[dict[str, Any]] = []

    for sym in sorted(df["symbol"].unique()):
        sym_df = df.loc[df["symbol"] == sym]
        res = scan_symbol_ohlcv(
            sym,
            sym_df,
            ret_threshold=ret_threshold,
            reversal_tol=reversal_tol,
            reversal_max_days=reversal_max_days,
            min_zero_vol_run=min_zero_vol_run,
            max_calendar_gap_days=max_calendar_gap_days,
        )
        per_symbol[sym] = res
        summary_rows.append(res["summary"])
        big_return_rows.extend(res["big_returns"])

    summary_df = pd.DataFrame(summary_rows)
    big_returns_df = (
        pd.DataFrame(big_return_rows)
        if big_return_rows
        else pd.DataFrame(
            columns=[
                "symbol",
                "trade_date",
                "prev_close",
                "close",
                "next_close",
                "ret",
                "next_ret",
                "classification",
            ]
        )
    )

    return {
        "summary_df": summary_df,
        "big_returns_df": big_returns_df,
        "per_symbol": per_symbol,
    }


def _index_returns_series(index_df: pd.DataFrame | None) -> pd.Series:
    if index_df is None or index_df.empty:
        return pd.Series(dtype=float)
    idx = index_df.copy()
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.date
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce").astype(float)
    idx = idx.sort_values("trade_date", kind="mergesort").drop_duplicates("trade_date", keep="last")
    return idx.set_index("trade_date")["close"].pct_change().dropna()


def analyze_outlier_impact(
    ohlcv_df: pd.DataFrame,
    index_df: pd.DataFrame | None,
    symbols: Sequence[str] = OUTLIER_SYMBOLS,
    window_rows: int = OUTLIER_WINDOW_ROWS,
    top_n: int = OUTLIER_TOP_N,
) -> dict[str, dict[str, Any]]:
    """
    For each requested symbol (default TECHM and ONGC), inspect the last `window_rows`
    trading bars: extract top `top_n` largest |daily returns| and compare 30d realised vol
    and 252d beta before vs after dropping the single worst bar in each metric's window.
    """
    idx_ret = _index_returns_series(index_df)
    results: dict[str, dict[str, Any]] = {}

    if ohlcv_df is None or ohlcv_df.empty:
        return results

    df = ohlcv_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    for raw_sym in symbols:
        sym = str(raw_sym).strip().upper()
        sym_df = df.loc[df["symbol"] == sym]
        if sym_df.empty:
            results[sym] = {"present": False}
            continue

        _, dedup = _prepare_symbol_frame(sym_df)
        tail = dedup.tail(window_rows).copy()
        close_s = tail.set_index("trade_date")["close"].astype(float).dropna()
        rets_252 = close_s.pct_change().dropna()
        rets_252 = rets_252.replace([np.inf, -np.inf], np.nan).dropna()

        if rets_252.empty:
            results[sym] = {"present": True, "rows_in_window": int(len(close_s)), "top_returns": []}
            continue

        top_idx = rets_252.abs().sort_values(ascending=False).head(top_n).index
        top_returns = [
            {
                "trade_date": dt,
                "close": float(close_s.loc[dt]),
                "ret": float(rets_252.loc[dt]),
            }
            for dt in top_idx
        ]

        # 30d realised vol: drop the single worst day within the trailing 30d return window
        vol_before = realised_vol_30d(close_s)
        rets_30 = rets_252.iloc[-30:]
        worst_30_date = rets_30.abs().idxmax()
        worst_30_ret = float(rets_30.loc[worst_30_date])
        vol_after = realised_vol_30d(close_s.drop(index=worst_30_date))

        # 252d beta: drop the single worst day within the 252d window
        beta_before = beta_252d(rets_252, idx_ret) if not idx_ret.empty else float("nan")
        worst_252_date = rets_252.abs().idxmax()
        worst_252_ret = float(rets_252.loc[worst_252_date])
        close_drop_252 = close_s.drop(index=worst_252_date)
        beta_after = (
            beta_252d(close_drop_252.pct_change().dropna(), idx_ret)
            if not idx_ret.empty
            else float("nan")
        )

        results[sym] = {
            "present": True,
            "rows_in_window": int(len(close_s)),
            "window_start": close_s.index[0],
            "window_end": close_s.index[-1],
            "top_returns": top_returns,
            "vol_30d_before": float(vol_before),
            "vol_30d_after": float(vol_after),
            "vol_30d_worst_date": worst_30_date,
            "vol_30d_worst_ret": worst_30_ret,
            "beta_252d_before": float(beta_before),
            "beta_252d_after": float(beta_after),
            "beta_252d_worst_date": worst_252_date,
            "beta_252d_worst_ret": worst_252_ret,
        }

    return results


def _fmt_pct(val: float, decimals: int = 2) -> str:
    if val is None or not np.isfinite(float(val)):
        return "n/a"
    return f"{float(val) * 100:.{decimals}f}%"


def _fmt_num(val: float, decimals: int = 4) -> str:
    if val is None or not np.isfinite(float(val)):
        return "n/a"
    return f"{float(val):.{decimals}f}"


def render_scan_markdown(
    scan_result: dict[str, Any],
    impact_result: dict[str, dict[str, Any]],
) -> str:
    """Render `reports/signals/ohlcv_scan.md`."""
    summary_df: pd.DataFrame = scan_result["summary_df"]
    big_df: pd.DataFrame = scan_result["big_returns_df"]
    per_symbol: dict[str, dict[str, Any]] = scan_result["per_symbol"]

    lines: list[str] = [
        "# Task F1: Read-Only OHLCV Full-History Integrity Scan",
        "",
        f"- **Symbols scanned**: {len(summary_df)}",
        f"- **Total OHLCV rows**: {int(summary_df['rows'].sum()) if not summary_df.empty else 0}",
        f"- **Return spike threshold**: `|daily return| > {RETURN_THRESHOLD:.0%}` (reversal glitch if undone within {REVERSAL_MAX_DAYS} trading days within +/-{REVERSAL_TOL:.0%})",
        f"- **Other checks**: `close <= 0`, `close outside [low, high]`, `high < low`, `zero-volume runs >= {MIN_ZERO_VOL_RUN}`, `calendar gaps > {MAX_CALENDAR_GAP_DAYS}d`, `duplicate dates`",
        "",
        "## 1. Universe Summary",
        "",
    ]

    if summary_df.empty:
        lines.append("_No OHLCV rows found in database._")
    else:
        totals = {
            "big_ret_total": int(summary_df["big_ret_total"].sum()),
            "reversal_glitches": int(summary_df["reversal_glitches"].sum()),
            "reversal_recoveries": int(summary_df["reversal_recoveries"].sum()),
            "candidate_real_events": int(summary_df["candidate_real_events"].sum()),
            "close_lte_zero": int(summary_df["close_lte_zero"].sum()),
            "close_outside_hl": int(summary_df["close_outside_hl"].sum()),
            "high_lt_low": int(summary_df["high_lt_low"].sum()),
            "zero_vol_runs_gte3": int(summary_df["zero_vol_runs_gte3"].sum()),
            "calendar_gaps_gt7": int(summary_df["calendar_gaps_gt7"].sum()),
            "duplicate_date_rows": int(summary_df["duplicate_date_rows"].sum()),
        }
        lines.extend(
            [
                f"- **Reversal glitches (spike bars)**: {totals['reversal_glitches']} (plus {totals['reversal_recoveries']} recovery legs)",
                f"- **Candidate real events (`|ret| > 25%`)**: {totals['candidate_real_events']}",
                f"- **`close <= 0`**: {totals['close_lte_zero']}",
                f"- **`close` outside `[low, high]`**: {totals['close_outside_hl']}",
                f"- **`high < low`**: {totals['high_lt_low']}",
                f"- **Zero-volume runs >= {MIN_ZERO_VOL_RUN}**: {totals['zero_vol_runs_gte3']}",
                f"- **Calendar gaps > {MAX_CALENDAR_GAP_DAYS} days**: {totals['calendar_gaps_gt7']}",
                f"- **Duplicate date rows**: {totals['duplicate_date_rows']}",
                "",
                "| Symbol | Rows | First Date | Last Date | Glitches | Real >25% | close<=0 | Out [L,H] | H<L | 0-Vol>=3 | Gap>7d | Dups |",
                "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary_df.itertuples(index=False):
            lines.append(
                f"| `{row.symbol}` | {row.rows} | `{row.first_date}` | `{row.last_date}` | "
                f"{row.reversal_glitches} | {row.candidate_real_events} | "
                f"{row.close_lte_zero} | {row.close_outside_hl} | {row.high_lt_low} | "
                f"{row.zero_vol_runs_gte3} | {row.calendar_gaps_gt7} | {row.duplicate_date_rows} |"
            )

    lines.extend(["", "## 2. Large Daily Returns (`|daily return| > 25%`)", ""])
    if big_df.empty:
        lines.append("None detected.")
    else:
        lines.extend(
            [
                "| Symbol | Date | Prev Close | Close | Next Close | Daily Ret | Next Ret | Classification |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in big_df.sort_values(["symbol", "trade_date"]).itertuples(index=False):
            lines.append(
                f"| `{row.symbol}` | `{row.trade_date}` | {row.prev_close:.2f} | {row.close:.2f} | "
                f"{_fmt_num(row.next_close, 2)} | {row.ret:+.2%} | {_fmt_pct(row.next_ret)} | `{row.classification}` |"
            )

    lines.extend(["", "## 3. Other Structural Anomalies (Non-Zero Findings Only)", ""])
    other_lines: list[str] = []
    for sym, res in sorted(per_symbol.items()):
        for item in res["close_non_pos"]:
            other_lines.append(f"- `{sym}` `close <= 0` on `{item['trade_date']}` (close={item['close']})")
        for item in res["close_outside_hl"]:
            other_lines.append(
                f"- `{sym}` `close outside [low, high]` on `{item['trade_date']}` "
                f"(low={item['low']}, close={item['close']}, high={item['high']})"
            )
        for item in res["high_lt_low"]:
            other_lines.append(
                f"- `{sym}` `high < low` on `{item['trade_date']}` (low={item['low']}, high={item['high']})"
            )
        for item in res["zero_vol_runs"]:
            other_lines.append(
                f"- `{sym}` zero-volume run of {item['length']} bars: `{item['start_date']}` to `{item['end_date']}`"
            )
        for item in res["calendar_gaps"]:
            other_lines.append(
                f"- `{sym}` calendar gap of {item['calendar_days']} days: `{item['prev_date']}` -> `{item['next_date']}`"
            )
        if res["duplicate_dates"]:
            sample_dups = ", ".join(str(d) for d in res["duplicate_dates"][:5])
            other_lines.append(f"- `{sym}` duplicate trade dates: {sample_dups}")

    if other_lines:
        lines.extend(other_lines)
    else:
        lines.append(
            "None detected across all scanned symbols for `close <= 0`, `close outside [low, high]`, "
            "`high < low`, zero-volume runs >= 3, calendar gaps > 7d, or duplicate dates."
        )

    lines.extend(["", f"## 4. Outlier Impact Deep-Dive ({', '.join(OUTLIER_SYMBOLS)}, Last {OUTLIER_WINDOW_ROWS} Rows)", ""])
    for sym in OUTLIER_SYMBOLS:
        info = impact_result.get(sym, {"present": False})
        lines.append(f"### {sym}")
        lines.append("")
        if not info.get("present") or not info.get("top_returns"):
            lines.append("_No data in window._")
            lines.append("")
            continue

        lines.extend(
            [
                f"- **Window**: `{info['window_start']}` to `{info['window_end']}` ({info['rows_in_window']} rows)",
                f"- **30d realised vol (raw)**: `{_fmt_pct(info['vol_30d_before'])}`",
                f"- **30d realised vol (drop worst 30d bar `{info['vol_30d_worst_date']}`, ret `{info['vol_30d_worst_ret']:+.2%}`)**: `{_fmt_pct(info['vol_30d_after'])}`",
                f"- **252d beta (raw)**: `{_fmt_num(info['beta_252d_before'], 4)}`",
                f"- **252d beta (drop worst 252d bar `{info['beta_252d_worst_date']}`, ret `{info['beta_252d_worst_ret']:+.2%}`)**: `{_fmt_num(info['beta_252d_after'], 4)}`",
                "",
                f"Top {OUTLIER_TOP_N} largest `|daily returns|` in last {OUTLIER_WINDOW_ROWS} rows:",
                "",
                "| Rank | Date | Close | Daily Return |",
                "|---:|---|---:|---:|",
            ]
        )
        for rank, item in enumerate(info["top_returns"], start=1):
            lines.append(
                f"| {rank} | `{item['trade_date']}` | {item['close']:.2f} | {item['ret']:+.2%} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def format_console_summary(
    scan_result: dict[str, Any],
    impact_result: dict[str, dict[str, Any]],
) -> str:
    """Format a short console summary including TECHM and ONGC outlier impact."""
    summary_df: pd.DataFrame = scan_result["summary_df"]
    big_df: pd.DataFrame = scan_result["big_returns_df"]

    n_syms = len(summary_df)
    n_rows = int(summary_df["rows"].sum()) if not summary_df.empty else 0
    n_glitches = int(summary_df["reversal_glitches"].sum()) if not summary_df.empty else 0
    n_real = int(summary_df["candidate_real_events"].sum()) if not summary_df.empty else 0
    n_struct = (
        int(
            summary_df[
                [
                    "close_lte_zero",
                    "close_outside_hl",
                    "high_lt_low",
                    "zero_vol_runs_gte3",
                    "calendar_gaps_gt7",
                    "duplicate_date_rows",
                ]
            ]
            .sum()
            .sum()
        )
        if not summary_df.empty
        else 0
    )

    lines: list[str] = [
        f"OHLCV Full-History Scan: {n_syms} symbols, {n_rows} rows",
        f"  |ret| > 25%: {n_glitches} reversal glitch(es), {n_real} candidate real event(s)",
        f"  Other checks (close<=0, out[L,H], H<L, 0-vol>=3, gap>7d, dups): {n_struct} issue(s)",
    ]

    if not big_df.empty:
        flagged = big_df[big_df["classification"] != "reversal_glitch_recovery"].sort_values(
            ["symbol", "trade_date"]
        )
        lines.append("  Flagged |ret| > 25% events:")
        for row in flagged.itertuples(index=False):
            lines.append(
                f"    {row.symbol:<10} {row.trade_date}  close={row.close:9.2f}  "
                f"ret={row.ret:+7.2%}  next_ret={_fmt_pct(row.next_ret):>7}  [{row.classification}]"
            )

    for sym in OUTLIER_SYMBOLS:
        info = impact_result.get(sym, {"present": False})
        if not info.get("present") or not info.get("top_returns"):
            lines.append(f"\n{sym}: no data in last {OUTLIER_WINDOW_ROWS} rows")
            continue
        lines.append(
            f"\n{sym} (last {info['rows_in_window']} rows: {info['window_start']} .. {info['window_end']}):"
        )
        lines.append(
            f"  30d vol: {_fmt_pct(info['vol_30d_before'])} -> {_fmt_pct(info['vol_30d_after'])} "
            f"(dropped worst 30d day {info['vol_30d_worst_date']}, ret {info['vol_30d_worst_ret']:+.2%})"
        )
        lines.append(
            f"  252d beta: {_fmt_num(info['beta_252d_before'], 4)} -> {_fmt_num(info['beta_252d_after'], 4)} "
            f"(dropped worst 252d day {info['beta_252d_worst_date']}, ret {info['beta_252d_worst_ret']:+.2%})"
        )
        lines.append(f"  Top {OUTLIER_TOP_N} |daily returns|:")
        for rank, item in enumerate(info["top_returns"], start=1):
            lines.append(
                f"    {rank:2d}. {item['trade_date']}  close={item['close']:9.2f}  ret={item['ret']:+7.2%}"
            )

    return "\n".join(lines)


def _query_ohlcv_full(conn: Connection) -> pd.DataFrame:
    rows = conn.execute(
        text(
            """
            SELECT symbol, timestamp, open, high, low, close, volume
            FROM ohlcv
            ORDER BY symbol, timestamp
            """
        )
    ).fetchall()
    return (
        pd.DataFrame(rows, columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        if rows
        else pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    )


def run_scan(output_path: Path = DEFAULT_SCAN_REPORT) -> dict[str, Any]:
    """Read full OHLCV history (read-only), run all checks, and write `ohlcv_scan.md`."""
    with connection_scope() as conn:
        ohlcv_df = _query_ohlcv_full(conn)

    index_df = load_index()
    scan_result = scan_all_ohlcv(ohlcv_df)
    impact_result = analyze_outlier_impact(ohlcv_df, index_df)

    report_md = render_scan_markdown(scan_result, impact_result)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_md, encoding="utf-8")
    logger.info("Wrote OHLCV history scan report to %s", out)

    console_summary = format_console_summary(scan_result, impact_result)
    return {
        "output_path": out,
        "scan_result": scan_result,
        "impact_result": impact_result,
        "console_summary": console_summary,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only full-history data integrity scan of TimescaleDB ohlcv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SCAN_REPORT,
        help=f"Output markdown path (default: {DEFAULT_SCAN_REPORT}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        run_scan(output_path=args.output)
    except (SQLAlchemyError, OSError) as exc:
        detail = str(getattr(exc, "orig", exc)).splitlines()[0].strip()
        logger.error("database unreachable: %s", detail)
        return 1
    return 0


if __name__ == "__main__":
    cli_args = _parse_args()
    try:
        res = run_scan(output_path=cli_args.output)
        print(res["console_summary"])
        print(f"\nReport written to: {res['output_path']}")
    except (SQLAlchemyError, OSError) as exc:
        detail = str(getattr(exc, "orig", exc)).splitlines()[0].strip()
        logger.error("database unreachable: %s", detail)
        sys.exit(1)
    sys.exit(0)
