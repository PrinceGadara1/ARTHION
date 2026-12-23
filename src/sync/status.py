"""
src/sync/status.py

Strictly read-only freshness and gap audit across ARTHION stores.
Never calls the system clock: callers (main.py / tests) pass ``now_ist`` explicitly.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from config import settings
from config.nse_holidays import NSE_HOLIDAYS
from src.database import postgres
from src.forecasting.dataset import DEFAULT_INDEX_PATH, load_index, strip_ticker_suffix
from src.utils.calendar import is_nse_trading_day
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MARKET_COMPLETE_TIME = time(16, 0)
DEFAULT_GAP_WINDOW_DAYS = 60
_MAX_CALENDAR_LOOKBACK_DAYS = 3650

STATUS_OK = "OK"
STATUS_STALE = "STALE"
STATUS_GAP = "GAP"
STATUS_EMPTY = "EMPTY"
STATUS_ERROR = "ERROR"


@dataclass(frozen=True)
class DatasetStatus:
    """Single row of the read-only data-status report."""

    name: str
    newest_date: date | None
    expected_date: date | None
    gaps_60d: int | None
    status: str
    detail: str = ""
    critical: bool = False


# ---------------------------------------------------------------------------
# Pure calendar helpers (no clock calls)
# ---------------------------------------------------------------------------
def last_completed_trading_day(
    as_of: date,
    *,
    after_close: bool = True,
    holidays: Iterable[str] | None = None,
) -> date:
    """
    Return the last completed NSE trading day relative to *as_of*.
    *as_of* itself is eligible only when *after_close* is True.
    """
    hols = NSE_HOLIDAYS if holidays is None else frozenset(holidays)
    candidate = as_of if after_close else as_of - timedelta(days=1)
    for _ in range(_MAX_CALENDAR_LOOKBACK_DAYS):
        if is_nse_trading_day(candidate.isoformat(), holidays=hols):
            return candidate
        candidate -= timedelta(days=1)
    raise ValueError(f"No NSE trading day found within {_MAX_CALENDAR_LOOKBACK_DAYS} days of {as_of}")


def resolve_expected_date(
    now_ist: datetime,
    *,
    as_of: date | None = None,
    holidays: Iterable[str] | None = None,
) -> tuple[date, date]:
    """
    Resolve ``(reference_date, expected_trading_date)`` without reading the clock.

    When *as_of* is supplied, it is treated as a completed end-of-day date.
    Otherwise *now_ist* determines whether today is past 16:00 IST.
    """
    if as_of is not None:
        return as_of, last_completed_trading_day(as_of, after_close=True, holidays=holidays)

    if now_ist.tzinfo is None:
        ist_dt = now_ist.replace(tzinfo=IST)
    else:
        ist_dt = now_ist.astimezone(IST)
    ref_date = ist_dt.date()
    after_close = ist_dt.timetz().replace(tzinfo=None) >= MARKET_COMPLETE_TIME
    return ref_date, last_completed_trading_day(ref_date, after_close=after_close, holidays=holidays)


def recent_trading_days(
    expected_date: date,
    window: int = DEFAULT_GAP_WINDOW_DAYS,
    *,
    holidays: Iterable[str] | None = None,
) -> list[date]:
    """Return the *window* most recent NSE trading days ending on *expected_date* (ascending)."""
    if window <= 0:
        return []
    hols = NSE_HOLIDAYS if holidays is None else frozenset(holidays)
    days: list[date] = []
    candidate = expected_date
    for _ in range(_MAX_CALENDAR_LOOKBACK_DAYS):
        if is_nse_trading_day(candidate.isoformat(), holidays=hols):
            days.append(candidate)
            if len(days) == window:
                days.reverse()
                return days
        candidate -= timedelta(days=1)
    raise ValueError(
        f"Could not collect {window} NSE trading days within {_MAX_CALENDAR_LOOKBACK_DAYS} days of {expected_date}"
    )


def count_gaps(
    present_dates: Iterable[date],
    expected_days: Sequence[date],
    *,
    start_on_or_after: date | None = None,
) -> int:
    """Count expected trading days missing from *present_dates*."""
    present = {d for d in present_dates if d is not None}
    required = [
        d for d in expected_days if start_on_or_after is None or d >= start_on_or_after
    ]
    return sum(1 for d in required if d not in present)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _to_date(value: Any, *, naive_tz: ZoneInfo = IST) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=naive_tz)
        return dt.astimezone(IST).date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        ts = pd.to_datetime(raw, errors="coerce")
        if pd.isna(ts):
            return None
        parsed = ts.to_pydatetime()
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive_tz)
    return parsed.astimezone(IST).date()


def _short_error(exc: Exception) -> str:
    msg = " ".join(str(exc).strip().split())
    if not msg:
        return type(exc).__name__
    return f"{type(exc).__name__}: {msg}"[:140]


def _classify_series(
    newest_date: date | None,
    expected_date: date,
    gaps: int | None,
    *,
    has_rows: bool,
    extra_gap: bool = False,
) -> str:
    if not has_rows:
        return STATUS_EMPTY
    if newest_date is None or newest_date < expected_date:
        return STATUS_STALE
    if (gaps is not None and gaps > 0) or extra_gap:
        return STATUS_GAP
    return STATUS_OK


def _bare_symbols(symbols: Iterable[str] | None) -> list[str]:
    source = settings.NIFTY_50_TICKERS if symbols is None else symbols
    return sorted({strip_ticker_suffix(s) for s in source if str(s).strip()})


def _error_row(
    name: str,
    expected_date: date | None,
    exc: Exception,
    *,
    critical: bool = False,
) -> DatasetStatus:
    logger.warning("data-status check failed for %s: %s", name, exc)
    return DatasetStatus(
        name=name,
        newest_date=None,
        expected_date=expected_date,
        gaps_60d=None,
        status=STATUS_ERROR,
        detail=_short_error(exc),
        critical=critical,
    )


def _safe_multi_check(
    name: str,
    expected_date: date | None,
    fn: Callable[[], list[DatasetStatus]],
    *,
    critical: bool = False,
) -> list[DatasetStatus]:
    try:
        return fn()
    except Exception as exc:
        return [_error_row(name, expected_date, exc, critical=critical)]


def _safe_single_check(
    name: str,
    expected_date: date | None,
    fn: Callable[[], DatasetStatus],
    *,
    critical: bool = False,
) -> DatasetStatus:
    try:
        return fn()
    except Exception as exc:
        return _error_row(name, expected_date, exc, critical=critical)


# ---------------------------------------------------------------------------
# TimescaleDB / PostgreSQL checks (strictly SELECT)
# ---------------------------------------------------------------------------
def check_ohlcv(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
    *,
    symbols: Iterable[str] | None = None,
    symbol_history_start: dict[str, str] | None = None,
) -> list[DatasetStatus]:
    """Check ohlcv freshness, 60-day gaps, and duplicate IST dates per symbol."""
    configured = _bare_symbols(symbols)
    history_start = (
        settings.SYMBOL_HISTORY_START
        if symbol_history_start is None
        else symbol_history_start
    )
    window_start = expected_days[0] if expected_days else expected_date

    summary_sql = text(
        """
        SELECT
            symbol,
            MAX((timestamp AT TIME ZONE 'Asia/Kolkata')::date) AS newest_date,
            COUNT(*) AS total_rows
        FROM ohlcv
        GROUP BY symbol
        """
    )
    dates_sql = text(
        """
        SELECT
            symbol,
            (timestamp AT TIME ZONE 'Asia/Kolkata')::date AS trade_date
        FROM ohlcv
        WHERE (timestamp AT TIME ZONE 'Asia/Kolkata')::date >= :window_start
          AND (timestamp AT TIME ZONE 'Asia/Kolkata')::date <= :expected_date
        GROUP BY symbol, (timestamp AT TIME ZONE 'Asia/Kolkata')::date
        """
    )
    dups_sql = text(
        """
        SELECT
            symbol,
            (timestamp AT TIME ZONE 'Asia/Kolkata')::date AS trade_date,
            COUNT(*) AS row_count
        FROM ohlcv
        GROUP BY symbol, (timestamp AT TIME ZONE 'Asia/Kolkata')::date
        HAVING COUNT(*) > 1
        ORDER BY symbol, trade_date DESC
        """
    )

    with engine.connect() as conn:
        summary_rows = conn.execute(summary_sql).fetchall()
        date_rows = conn.execute(
            dates_sql,
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()
        dup_rows = conn.execute(dups_sql).fetchall()

    summary: dict[str, tuple[date | None, int]] = {}
    for sym, newest, total in summary_rows:
        clean = strip_ticker_suffix(str(sym))
        summary[clean] = (_to_date(newest), int(total))

    present_by_sym: dict[str, set[date]] = {}
    for sym, td in date_rows:
        clean = strip_ticker_suffix(str(sym))
        parsed_td = _to_date(td)
        if parsed_td is not None:
            present_by_sym.setdefault(clean, set()).add(parsed_td)

    dups_by_sym: dict[str, list[date]] = {}
    for sym, td, _cnt in dup_rows:
        clean = strip_ticker_suffix(str(sym))
        parsed_td = _to_date(td)
        if parsed_td is not None:
            dups_by_sym.setdefault(clean, []).append(parsed_td)

    all_symbols = sorted(set(configured) | set(summary.keys()))
    rows: list[DatasetStatus] = []
    for sym in all_symbols:
        newest, total = summary.get(sym, (None, 0))
        if total == 0:
            rows.append(
                DatasetStatus(
                    name=f"ohlcv:{sym}",
                    newest_date=None,
                    expected_date=expected_date,
                    gaps_60d=None,
                    status=STATUS_EMPTY,
                    detail="rows=0",
                    critical=sym in configured,
                )
            )
            continue

        start_str = history_start.get(sym)
        start_after = date.fromisoformat(start_str) if start_str else None
        gaps = count_gaps(
            present_by_sym.get(sym, set()),
            expected_days,
            start_on_or_after=start_after,
        )
        dup_dates = dups_by_sym.get(sym, [])
        status = _classify_series(
            newest,
            expected_date,
            gaps,
            has_rows=True,
            extra_gap=bool(dup_dates),
        )
        parts = [f"rows={total}"]
        if dup_dates:
            sample = ",".join(d.isoformat() for d in dup_dates[:3])
            parts.append(f"dup_ist_dates={len(dup_dates)} ({sample})")
        if sym not in configured:
            parts.append("unlisted")
        rows.append(
            DatasetStatus(
                name=f"ohlcv:{sym}",
                newest_date=newest,
                expected_date=expected_date,
                gaps_60d=gaps,
                status=status,
                detail=" ".join(parts),
                critical=sym in configured,
            )
        )
    return rows


def check_technical_indicators(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
    *,
    symbols: Iterable[str] | None = None,
) -> DatasetStatus:
    """Check technical_indicators newest IST date, 60-day gaps, and per-symbol lag."""
    configured = _bare_symbols(symbols)
    window_start = expected_days[0] if expected_days else expected_date

    sym_sql = text(
        """
        SELECT
            symbol,
            MAX((timestamp AT TIME ZONE 'Asia/Kolkata')::date) AS newest_date
        FROM technical_indicators
        GROUP BY symbol
        """
    )
    dates_sql = text(
        """
        SELECT DISTINCT (timestamp AT TIME ZONE 'Asia/Kolkata')::date AS trade_date
        FROM technical_indicators
        WHERE (timestamp AT TIME ZONE 'Asia/Kolkata')::date >= :window_start
          AND (timestamp AT TIME ZONE 'Asia/Kolkata')::date <= :expected_date
        """
    )

    with engine.connect() as conn:
        sym_rows = conn.execute(sym_sql).fetchall()
        date_rows = conn.execute(
            dates_sql,
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()

    if not sym_rows:
        return DatasetStatus(
            name="technical_indicators",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail="rows=0",
        )

    sym_newest = {
        strip_ticker_suffix(str(sym)): _to_date(newest) for sym, newest in sym_rows
    }
    valid_dates = [d for d in sym_newest.values() if d is not None]
    newest_overall = max(valid_dates) if valid_dates else None
    present_dates = [d for (td,) in date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_dates, expected_days)
    lagging = sum(1 for d in valid_dates if d < expected_date)
    missing_syms = len(set(configured) - set(sym_newest.keys()))
    status = _classify_series(
        newest_overall,
        expected_date,
        gaps,
        has_rows=True,
        extra_gap=lagging > 0,
    )
    detail = f"syms={len(sym_newest)}/{len(configured)} lagging={lagging} missing={missing_syms}"
    return DatasetStatus(
        name="technical_indicators",
        newest_date=newest_overall,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=detail,
    )


def _check_date_table(
    engine: Engine,
    *,
    name: str,
    summary_sql: str,
    dates_sql: str,
    expected_date: date,
    expected_days: Sequence[date],
    detail_builder: Callable[[Any, date | None], str],
    critical: bool = False,
) -> DatasetStatus:
    window_start = expected_days[0] if expected_days else expected_date
    with engine.connect() as conn:
        summary = conn.execute(text(summary_sql)).fetchone()
        date_rows = conn.execute(
            text(dates_sql),
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()

    newest = _to_date(summary[0]) if summary is not None else None
    total = int(summary[1]) if summary is not None and summary[1] is not None else 0
    if total == 0:
        return DatasetStatus(
            name=name,
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail="rows=0",
            critical=critical,
        )

    present_dates = [d for (td,) in date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    return DatasetStatus(
        name=name,
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=detail_builder(summary, newest),
        critical=critical,
    )


def check_fii_dii_flows(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    return _check_date_table(
        engine,
        name="fii_dii_flows",
        summary_sql="SELECT MAX(trade_date), COUNT(*) FROM fii_dii_flows",
        dates_sql=(
            "SELECT trade_date FROM fii_dii_flows "
            "WHERE trade_date >= :window_start AND trade_date <= :expected_date"
        ),
        expected_date=expected_date,
        expected_days=expected_days,
        detail_builder=lambda s, _newest: f"rows={int(s[1])}",
        critical=True,
    )


def check_macro_daily(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
    *,
    series_names: Iterable[str] | None = None,
) -> list[DatasetStatus]:
    configured = sorted(
        {
            str(s).strip().upper()
            for s in (
                settings.MACRO_SERIES_TICKERS.keys()
                if series_names is None
                else series_names
            )
            if str(s).strip()
        }
    )
    window_start = expected_days[0] if expected_days else expected_date

    summary_sql = text(
        """
        SELECT series, MAX(trade_date) AS newest_date, COUNT(*) AS total_rows
        FROM macro_daily
        GROUP BY series
        """
    )
    dates_sql = text(
        """
        SELECT series, trade_date
        FROM macro_daily
        WHERE trade_date >= :window_start AND trade_date <= :expected_date
        GROUP BY series, trade_date
        """
    )
    with engine.connect() as conn:
        summary_rows = conn.execute(summary_sql).fetchall()
        date_rows = conn.execute(
            dates_sql,
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()

    summary: dict[str, tuple[date | None, int]] = {
        str(series).strip().upper(): (_to_date(newest), int(total))
        for series, newest, total in summary_rows
    }
    present_by_series: dict[str, set[date]] = {}
    for series, td in date_rows:
        parsed_td = _to_date(td)
        if parsed_td is not None:
            present_by_series.setdefault(str(series).strip().upper(), set()).add(parsed_td)

    all_series = sorted(set(configured) | set(summary.keys()))
    rows: list[DatasetStatus] = []
    for ser in all_series:
        newest, total = summary.get(ser, (None, 0))
        if total == 0:
            rows.append(
                DatasetStatus(
                    name=f"macro_daily:{ser}",
                    newest_date=None,
                    expected_date=expected_date,
                    gaps_60d=None,
                    status=STATUS_EMPTY,
                    detail="rows=0",
                )
            )
            continue
        gaps = count_gaps(present_by_series.get(ser, set()), expected_days)
        status = _classify_series(newest, expected_date, gaps, has_rows=True)
        rows.append(
            DatasetStatus(
                name=f"macro_daily:{ser}",
                newest_date=newest,
                expected_date=expected_date,
                gaps_60d=gaps,
                status=status,
                detail=f"rows={total}",
            )
        )
    return rows


def check_fundamentals(
    engine: Engine,
    expected_date: date,
    reference_date: date,
    *,
    symbols: Iterable[str] | None = None,
) -> DatasetStatus:
    """Check fundamentals freshness (age in days) and per-column NULL counts."""
    configured = _bare_symbols(symbols)
    sql = text(
        """
        SELECT
            COUNT(*) AS total_rows,
            MAX((updated_at AT TIME ZONE 'Asia/Kolkata')::date) AS newest_date,
            MIN((updated_at AT TIME ZONE 'Asia/Kolkata')::date) AS oldest_date,
            COUNT(*) FILTER (WHERE pe_ratio IS NULL) AS null_pe,
            COUNT(*) FILTER (WHERE pb_ratio IS NULL) AS null_pb,
            COUNT(*) FILTER (WHERE market_cap IS NULL) AS null_mcap,
            COUNT(*) FILTER (WHERE roe IS NULL) AS null_roe,
            COUNT(*) FILTER (WHERE debt_equity IS NULL) AS null_de,
            COUNT(*) FILTER (WHERE revenue_growth IS NULL) AS null_rev
        FROM fundamentals
        """
    )
    with engine.connect() as conn:
        row = conn.execute(sql).fetchone()

    total = int(row[0]) if row is not None and row[0] is not None else 0
    if total == 0:
        return DatasetStatus(
            name="fundamentals",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail="rows=0",
        )

    newest = _to_date(row[1])
    oldest = _to_date(row[2])
    age_newest = (reference_date - newest).days if newest is not None else None
    age_oldest = (reference_date - oldest).days if oldest is not None else None
    nulls = (
        f"pe={int(row[3])},pb={int(row[4])},mcap={int(row[5])},"
        f"roe={int(row[6])},de={int(row[7])},rev={int(row[8])}"
    )
    age_part = (
        f"age={age_newest}d"
        if age_newest == age_oldest
        else f"age={age_newest}..{age_oldest}d"
    )
    status = _classify_series(newest, expected_date, None, has_rows=True)
    return DatasetStatus(
        name="fundamentals",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=None,
        status=status,
        detail=f"syms={total}/{len(configured)} {age_part} nulls({nulls})",
    )


def check_daily_sentiment(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    window_start = expected_days[0] if expected_days else expected_date
    with engine.connect() as conn:
        summary = conn.execute(
            text("SELECT MAX(trade_date), COUNT(*) FROM daily_sentiment")
        ).fetchone()
        date_rows = conn.execute(
            text(
                "SELECT DISTINCT trade_date FROM daily_sentiment "
                "WHERE trade_date >= :window_start AND trade_date <= :expected_date"
            ),
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()
        newest = _to_date(summary[0]) if summary is not None else None
        total = int(summary[1]) if summary is not None and summary[1] is not None else 0
        if total == 0:
            return DatasetStatus(
                name="daily_sentiment",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail="rows=0",
            )
        syms_newest = conn.execute(
            text("SELECT COUNT(DISTINCT symbol) FROM daily_sentiment WHERE trade_date = :d"),
            {"d": newest},
        ).scalar()

    present_dates = [d for (td,) in date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    return DatasetStatus(
        name="daily_sentiment",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=f"rows={total} syms_on_newest={int(syms_newest or 0)}",
    )


def check_trading_signals(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    window_start = expected_days[0] if expected_days else expected_date
    with engine.connect() as conn:
        summary = conn.execute(
            text("SELECT MAX(trade_date), COUNT(*) FROM trading_signals")
        ).fetchone()
        date_rows = conn.execute(
            text(
                "SELECT DISTINCT trade_date FROM trading_signals "
                "WHERE trade_date >= :window_start AND trade_date <= :expected_date"
            ),
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()
        newest = _to_date(summary[0]) if summary is not None else None
        total = int(summary[1]) if summary is not None and summary[1] is not None else 0
        if total == 0:
            return DatasetStatus(
                name="trading_signals",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail="rows=0",
            )
        syms_newest = conn.execute(
            text("SELECT COUNT(DISTINCT symbol) FROM trading_signals WHERE trade_date = :d"),
            {"d": newest},
        ).scalar()

    present_dates = [d for (td,) in date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    return DatasetStatus(
        name="trading_signals",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=f"rows={total} syms_on_newest={int(syms_newest or 0)}",
    )


def check_price_predictions(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    window_start = expected_days[0] if expected_days else expected_date
    with engine.connect() as conn:
        summary = conn.execute(
            text(
                """
                SELECT
                    MAX(trade_date),
                    COUNT(*),
                    STRING_AGG(DISTINCT model_name, ',' ORDER BY model_name)
                FROM price_predictions
                """
            )
        ).fetchone()
        date_rows = conn.execute(
            text(
                "SELECT DISTINCT trade_date FROM price_predictions "
                "WHERE trade_date >= :window_start AND trade_date <= :expected_date"
            ),
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()
        newest = _to_date(summary[0]) if summary is not None else None
        total = int(summary[1]) if summary is not None and summary[1] is not None else 0
        if total == 0:
            return DatasetStatus(
                name="price_predictions",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail="rows=0",
                critical=True,
            )
        syms_newest = conn.execute(
            text("SELECT COUNT(DISTINCT symbol) FROM price_predictions WHERE trade_date = :d"),
            {"d": newest},
        ).scalar()

    models = summary[2] or ""
    present_dates = [d for (td,) in date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    return DatasetStatus(
        name="price_predictions",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=f"rows={total} syms_on_newest={int(syms_newest or 0)} models={models}",
        critical=True,
    )


def check_nifty_predictions(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    return _check_date_table(
        engine,
        name="nifty_predictions",
        summary_sql=(
            "SELECT MAX(trade_date), COUNT(*), "
            "COUNT(*) FILTER (WHERE narrative IS NOT NULL) "
            "FROM nifty_predictions"
        ),
        dates_sql=(
            "SELECT trade_date FROM nifty_predictions "
            "WHERE trade_date >= :window_start AND trade_date <= :expected_date"
        ),
        expected_date=expected_date,
        expected_days=expected_days,
        detail_builder=lambda s, _newest: f"rows={int(s[1])} with_narrative={int(s[2] or 0)}",
        critical=True,
    )


def check_stock_analysis(
    engine: Engine,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    window_start = expected_days[0] if expected_days else expected_date
    with engine.connect() as conn:
        summary = conn.execute(
            text(
                """
                SELECT
                    MAX(trade_date) AS newest_date,
                    MAX(trade_date) FILTER (WHERE status = 'ok') AS newest_ok_date,
                    COUNT(*) AS total_rows,
                    COUNT(*) FILTER (WHERE status = 'ok') AS ok_count,
                    COUNT(*) FILTER (WHERE status = 'failed') AS failed_count,
                    COUNT(*) FILTER (WHERE status = 'skipped') AS skipped_count
                FROM stock_analysis
                """
            )
        ).fetchone()
        newest = _to_date(summary[0]) if summary is not None else None
        newest_ok = _to_date(summary[1]) if summary is not None else None
        total = int(summary[2]) if summary is not None and summary[2] is not None else 0
        if total == 0:
            return DatasetStatus(
                name="stock_analysis",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail="rows=0",
            )

        latest_counts = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) FILTER (WHERE status = 'ok'),
                    COUNT(*) FILTER (WHERE status = 'failed'),
                    COUNT(*) FILTER (WHERE status = 'skipped')
                FROM stock_analysis
                WHERE trade_date = :newest_date
                """
            ),
            {"newest_date": newest},
        ).fetchone()
        ok_date_rows = conn.execute(
            text(
                """
                SELECT DISTINCT trade_date
                FROM stock_analysis
                WHERE status = 'ok'
                  AND trade_date >= :window_start
                  AND trade_date <= :expected_date
                """
            ),
            {"window_start": window_start, "expected_date": expected_date},
        ).fetchall()

    present_ok_dates = [d for (td,) in ok_date_rows if (d := _to_date(td)) is not None]
    gaps = count_gaps(present_ok_dates, expected_days)
    status = _classify_series(newest_ok, expected_date, gaps, has_rows=True)
    ok_total, failed_total, skipped_total = (
        int(summary[3] or 0),
        int(summary[4] or 0),
        int(summary[5] or 0),
    )
    ok_latest, failed_latest, skipped_latest = (
        int(latest_counts[0] or 0) if latest_counts else 0,
        int(latest_counts[1] or 0) if latest_counts else 0,
        int(latest_counts[2] or 0) if latest_counts else 0,
    )
    ok_newest_str = newest_ok.isoformat() if newest_ok else "none"
    detail = (
        f"total(ok={ok_total},failed={failed_total},skipped={skipped_total}) "
        f"latest(ok={ok_latest},failed={failed_latest},skipped={skipped_latest}) "
        f"ok_newest={ok_newest_str}"
    )
    return DatasetStatus(
        name="stock_analysis",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=detail,
    )


# ---------------------------------------------------------------------------
# File / Mongo / Chroma / Calendar checks (strictly read-only)
# ---------------------------------------------------------------------------
def check_nifty_index(
    index_path: Path,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    """Check data/processed/nifty50_index.csv freshness and 60-day gaps."""
    if not index_path.is_file():
        return DatasetStatus(
            name="nifty50_index.csv",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail=f"missing file: {index_path}",
            critical=True,
        )

    df = load_index(index_path)
    if df.empty:
        return DatasetStatus(
            name="nifty50_index.csv",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail="rows=0",
            critical=True,
        )

    dates = [d for d in (_to_date(v) for v in df["trade_date"]) if d is not None]
    newest = max(dates) if dates else None
    gaps = count_gaps(dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=bool(dates))
    return DatasetStatus(
        name="nifty50_index.csv",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=f"rows={len(df)}",
        critical=True,
    )


def check_mongo_news(
    expected_date: date,
    expected_days: Sequence[date],
    *,
    mongo_uri: str | None = None,
    mongo_db: str | None = None,
    timeout_ms: int | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> DatasetStatus:
    """Check MongoDB news_articles freshness, articles per day, and unscored count."""
    from pymongo import MongoClient

    uri = settings.MONGO_URI if mongo_uri is None else mongo_uri
    db_name = settings.MONGO_DB if mongo_db is None else mongo_db
    timeout = settings.MONGO_TIMEOUT_MS if timeout_ms is None else timeout_ms
    factory = MongoClient if client_factory is None else client_factory

    client = factory(
        uri,
        serverSelectionTimeoutMS=timeout,
        connectTimeoutMS=timeout,
        socketTimeoutMS=timeout,
    )
    try:
        db = client[db_name]
        coll = db["news_articles"]
        cursor = coll.find(
            {},
            {
                "_id": 0,
                "published_ist": 1,
                "published_at": 1,
                "sentiment": 1,
            },
        )
        per_day: Counter[date] = Counter()
        total = 0
        unscored = 0
        no_finbert = 0
        no_vader = 0
        newest: date | None = None
        used_published_at = 0

        for doc in cursor:
            total += 1
            raw_ist = doc.get("published_ist")
            if raw_ist is not None:
                d = _to_date(raw_ist, naive_tz=IST)
            else:
                d = _to_date(doc.get("published_at"), naive_tz=ZoneInfo("UTC"))
                if d is not None:
                    used_published_at += 1
            if d is not None:
                per_day[d] += 1
                if newest is None or d > newest:
                    newest = d

            sentiment = doc.get("sentiment")
            if not isinstance(sentiment, dict) or not sentiment:
                unscored += 1
                no_finbert += 1
                no_vader += 1
            else:
                has_fb = isinstance(sentiment.get("finbert"), dict) and bool(sentiment["finbert"])
                has_vd = isinstance(sentiment.get("vader"), dict) and bool(sentiment["vader"])
                if not has_fb:
                    no_finbert += 1
                if not has_vd:
                    no_vader += 1
                if not has_fb and not has_vd:
                    unscored += 1
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    if total == 0:
        return DatasetStatus(
            name="mongo:news_articles",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail="docs=0",
        )

    expected_set = set(expected_days)
    window_counts = sum(cnt for d, cnt in per_day.items() if d in expected_set)
    avg_per_day = window_counts / len(expected_days) if expected_days else 0.0
    latest_cnt = per_day.get(newest, 0) if newest is not None else 0
    gaps = count_gaps(per_day.keys(), expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    detail = (
        f"docs={total} latest_cnt={latest_cnt} avg60={avg_per_day:.1f}/d "
        f"unscored={unscored} (no_fb={no_finbert},no_vd={no_vader})"
    )
    if used_published_at:
        detail += f" field=published_at({used_published_at})"
    return DatasetStatus(
        name="mongo:news_articles",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=detail,
    )


def check_chroma(
    chroma_dir: Path,
    collection_name: str,
    expected_date: date,
    expected_days: Sequence[date],
) -> DatasetStatus:
    """Check Chroma news_chunks newest date strictly read-only via SQLite mode=ro."""
    db_path = chroma_dir / "chroma.sqlite3"
    if not db_path.is_file():
        return DatasetStatus(
            name=f"chroma:{collection_name}",
            newest_date=None,
            expected_date=expected_date,
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail=f"missing file: {db_path}",
        )

    ro_uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    try:
        coll_row = conn.execute(
            "SELECT id FROM collections WHERE name = ?",
            (collection_name,),
        ).fetchone()
        if coll_row is None:
            return DatasetStatus(
                name=f"chroma:{collection_name}",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail=f"collection '{collection_name}' not found",
            )
        coll_id = coll_row[0]

        chunk_count = int(
            conn.execute(
                """
                SELECT COUNT(DISTINCT e.id)
                FROM embeddings e
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                """,
                (coll_id,),
            ).fetchone()[0]
        )
        if chunk_count == 0:
            return DatasetStatus(
                name=f"chroma:{collection_name}",
                newest_date=None,
                expected_date=expected_date,
                gaps_60d=None,
                status=STATUS_EMPTY,
                detail="chunks=0",
            )

        int_dates = [
            int(row[0])
            for row in conn.execute(
                """
                SELECT DISTINCT em.int_value
                FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                  AND em.key = 'published_date'
                  AND em.int_value IS NOT NULL
                """,
                (coll_id,),
            ).fetchall()
        ]
        present_dates: list[date] = []
        if int_dates:
            for yyyymmdd in int_dates:
                try:
                    present_dates.append(date.fromisoformat(f"{yyyymmdd:08d}"))
                except ValueError:
                    continue
        else:
            ts_rows = conn.execute(
                """
                SELECT DISTINCT em.int_value
                FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                  AND em.key = 'published_ts'
                  AND em.int_value IS NOT NULL
                """,
                (coll_id,),
            ).fetchall()
            for (epoch,) in ts_rows:
                try:
                    present_dates.append(
                        datetime.fromtimestamp(int(epoch), tz=IST).date()
                    )
                except (ValueError, OverflowError, OSError):
                    continue
    finally:
        conn.close()

    newest = max(present_dates) if present_dates else None
    gaps = count_gaps(present_dates, expected_days)
    status = _classify_series(newest, expected_date, gaps, has_rows=True)
    return DatasetStatus(
        name=f"chroma:{collection_name}",
        newest_date=newest,
        expected_date=expected_date,
        gaps_60d=gaps,
        status=status,
        detail=f"chunks={chunk_count}",
    )


def check_next_year_holidays(
    reference_date: date,
    *,
    holidays: Iterable[str] | None = None,
) -> DatasetStatus:
    """Verify whether NSE holidays for reference_date.year + 1 are loaded."""
    hols = NSE_HOLIDAYS if holidays is None else frozenset(holidays)
    next_year = reference_date.year + 1
    prefix = f"{next_year}-"
    next_year_dates = sorted(
        d for d in (_to_date(h) for h in hols if str(h).startswith(prefix)) if d is not None
    )
    all_dates = sorted(d for d in (_to_date(h) for h in hols) if d is not None)
    max_year = all_dates[-1].year if all_dates else None

    if not next_year_dates:
        return DatasetStatus(
            name=f"nse_holidays:{next_year}",
            newest_date=all_dates[-1] if all_dates else None,
            expected_date=date(next_year, 1, 1),
            gaps_60d=None,
            status=STATUS_EMPTY,
            detail=f"loaded=0 max_year={max_year}",
        )

    return DatasetStatus(
        name=f"nse_holidays:{next_year}",
        newest_date=next_year_dates[-1],
        expected_date=date(next_year, 1, 1),
        gaps_60d=None,
        status=STATUS_OK,
        detail=f"loaded={len(next_year_dates)} max_year={max_year}",
    )


# ---------------------------------------------------------------------------
# Orchestration, exit code & formatting
# ---------------------------------------------------------------------------
def collect_data_status(
    *,
    now_ist: datetime,
    as_of: date | None = None,
    gap_window: int = DEFAULT_GAP_WINDOW_DAYS,
    engine: Engine | None = None,
    mongo_client_factory: Callable[..., Any] | None = None,
    index_path: Path | None = None,
    chroma_dir: Path | None = None,
    chroma_collection: str | None = None,
    holidays: Iterable[str] | None = None,
    symbols: Iterable[str] | None = None,
    macro_series: Iterable[str] | None = None,
    symbol_history_start: dict[str, str] | None = None,
) -> tuple[date, date, list[DatasetStatus]]:
    """
    Run all read-only data-status checks and return ``(reference_date, expected_date, rows)``.
    Individual store failures produce ``ERROR`` rows without aborting other checks.
    """
    ref_date, expected_date = resolve_expected_date(now_ist, as_of=as_of, holidays=holidays)
    expected_days = recent_trading_days(expected_date, gap_window, holidays=holidays)
    rows: list[DatasetStatus] = []

    pg_engine = engine
    pg_init_error: Exception | None = None
    if pg_engine is None:
        try:
            pg_engine = postgres.get_engine()
        except Exception as exc:
            pg_init_error = exc

    def _pg_single(
        name: str,
        fn: Callable[[Engine], DatasetStatus],
        *,
        critical: bool = False,
    ) -> DatasetStatus:
        if pg_engine is None:
            return _error_row(name, expected_date, pg_init_error or RuntimeError("no engine"), critical=critical)
        return _safe_single_check(name, expected_date, lambda: fn(pg_engine), critical=critical)

    def _pg_multi(
        name: str,
        fn: Callable[[Engine], list[DatasetStatus]],
        *,
        critical: bool = False,
    ) -> list[DatasetStatus]:
        if pg_engine is None:
            return [_error_row(name, expected_date, pg_init_error or RuntimeError("no engine"), critical=critical)]
        return _safe_multi_check(name, expected_date, lambda: fn(pg_engine), critical=critical)

    rows.extend(
        _pg_multi(
            "ohlcv",
            lambda eng: check_ohlcv(
                eng,
                expected_date,
                expected_days,
                symbols=symbols,
                symbol_history_start=symbol_history_start,
            ),
            critical=True,
        )
    )
    rows.append(
        _pg_single(
            "technical_indicators",
            lambda eng: check_technical_indicators(
                eng, expected_date, expected_days, symbols=symbols
            ),
        )
    )
    rows.append(
        _safe_single_check(
            "nifty50_index.csv",
            expected_date,
            lambda: check_nifty_index(
                DEFAULT_INDEX_PATH if index_path is None else Path(index_path),
                expected_date,
                expected_days,
            ),
            critical=True,
        )
    )
    rows.append(
        _pg_single(
            "fii_dii_flows",
            lambda eng: check_fii_dii_flows(eng, expected_date, expected_days),
            critical=True,
        )
    )
    rows.extend(
        _pg_multi(
            "macro_daily",
            lambda eng: check_macro_daily(
                eng, expected_date, expected_days, series_names=macro_series
            ),
        )
    )
    rows.append(
        _pg_single(
            "fundamentals",
            lambda eng: check_fundamentals(
                eng, expected_date, ref_date, symbols=symbols
            ),
        )
    )
    rows.append(
        _safe_single_check(
            "mongo:news_articles",
            expected_date,
            lambda: check_mongo_news(
                expected_date,
                expected_days,
                client_factory=mongo_client_factory,
            ),
        )
    )
    rows.append(
        _pg_single(
            "daily_sentiment",
            lambda eng: check_daily_sentiment(eng, expected_date, expected_days),
        )
    )
    target_chroma_dir = settings.CHROMA_DIR if chroma_dir is None else Path(chroma_dir)
    target_chroma_coll = (
        settings.CHROMA_COLLECTION if chroma_collection is None else chroma_collection
    )
    rows.append(
        _safe_single_check(
            f"chroma:{target_chroma_coll}",
            expected_date,
            lambda: check_chroma(
                target_chroma_dir, target_chroma_coll, expected_date, expected_days
            ),
        )
    )
    rows.append(
        _pg_single(
            "trading_signals",
            lambda eng: check_trading_signals(eng, expected_date, expected_days),
        )
    )
    rows.append(
        _pg_single(
            "price_predictions",
            lambda eng: check_price_predictions(eng, expected_date, expected_days),
            critical=True,
        )
    )
    rows.append(
        _pg_single(
            "nifty_predictions",
            lambda eng: check_nifty_predictions(eng, expected_date, expected_days),
            critical=True,
        )
    )
    rows.append(
        _pg_single(
            "stock_analysis",
            lambda eng: check_stock_analysis(eng, expected_date, expected_days),
        )
    )
    rows.append(
        _safe_single_check(
            f"nse_holidays:{ref_date.year + 1}",
            date(ref_date.year + 1, 1, 1),
            lambda: check_next_year_holidays(ref_date, holidays=holidays),
        )
    )
    return ref_date, expected_date, rows


def exit_code_for_status(rows: Sequence[DatasetStatus]) -> int:
    """Return 1 if prices, index, flows, or predictions are STALE; otherwise 0."""
    for row in rows:
        if row.critical and row.status == STATUS_STALE:
            return 1
    return 0


def format_report(
    rows: Sequence[DatasetStatus],
    *,
    reference_date: date,
    expected_date: date,
    gap_window: int = DEFAULT_GAP_WINDOW_DAYS,
) -> str:
    """Render status rows as an aligned plain-text table."""
    headers = (
        "DATASET",
        "NEWEST",
        "EXPECTED",
        f"GAPS({gap_window}d)",
        "STATUS",
        "DETAIL",
    )
    table_rows = [
        (
            row.name,
            row.newest_date.isoformat() if row.newest_date else "-",
            row.expected_date.isoformat() if row.expected_date else "-",
            str(row.gaps_60d) if row.gaps_60d is not None else "-",
            row.status,
            row.detail,
        )
        for row in rows
    ]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in table_rows)) if table_rows else len(headers[i])
        for i in range(5)
    ]

    def _fmt(cols: Sequence[str]) -> str:
        padded = "  ".join(cols[i].ljust(widths[i]) for i in range(5))
        return f"{padded}  {cols[5]}" if cols[5] else padded

    lines = [
        f"ARTHION data-status (as_of={reference_date.isoformat()}, expected_trading_day={expected_date.isoformat()}, window={gap_window}d)",
        _fmt(headers),
        _fmt(tuple("-" * w for w in widths) + ("-" * 6,)),
    ]
    lines.extend(_fmt(r) for r in table_rows)

    counts = Counter(row.status for row in rows)
    summary = " ".join(
        f"{st}={counts.get(st, 0)}"
        for st in (STATUS_OK, STATUS_STALE, STATUS_GAP, STATUS_EMPTY, STATUS_ERROR)
    )
    code = exit_code_for_status(rows)
    lines.append("")
    lines.append(f"Summary: {summary} | exit_code={code}")
    return "\n".join(lines)
