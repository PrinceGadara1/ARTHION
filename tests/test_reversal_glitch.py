"""
tests/test_reversal_glitch.py

Synthetic, offline unit tests for reversal-glitch detection, validation,
audit reporting, and repair_symbol dry-run/apply behavior.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd

from src.data_ingestion.repair_symbol import repair_symbol
from src.forecasting.audit_data import audit_symbol_ohlcv, format_audit_report
from src.quality.validators import (
    ValidationResult,
    find_reversal_glitches,
    validate_no_reversal_glitch,
)


def _make_ohlcv_df(
    dates: list[str],
    closes: list[float],
    symbol: str = "TECHM",
) -> pd.DataFrame:
    ts = pd.to_datetime(dates).tz_localize("Asia/Kolkata").tz_convert("UTC")
    return pd.DataFrame(
        {
            "symbol": [symbol] * len(dates),
            "timestamp": ts,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [100_000] * len(dates),
            "vwap": closes,
        }
    )


def _make_yf_raw_df(dates: list[str], closes: list[float]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates).tz_localize("Asia/Kolkata"), name="Date")
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [100_000] * len(dates),
        },
        index=idx,
    )


class _FakeStore:
    def __init__(self, db_df: pd.DataFrame) -> None:
        self.db_df = db_df.copy()
        self.upsert_calls: list[pd.DataFrame] = []
        self.delete_calls: list[tuple[str, list[datetime]]] = []

    def get_ohlcv(
        self,
        symbols: str | list[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        sym = symbols if isinstance(symbols, str) else symbols[0]
        out = self.db_df[self.db_df["symbol"] == sym].copy()
        if start is not None and not out.empty:
            start_utc = pd.to_datetime(start, utc=True)
            out = out[pd.to_datetime(out["timestamp"], utc=True) >= start_utc]
        if end is not None and not out.empty:
            end_utc = pd.to_datetime(end, utc=True)
            out = out[pd.to_datetime(out["timestamp"], utc=True) <= end_utc]
        return out.reset_index(drop=True)

    def upsert_ohlcv(self, df: pd.DataFrame) -> int:
        self.upsert_calls.append(df.copy())
        return len(df)

    def delete_ohlcv(self, symbol: str, timestamps: list[datetime]) -> int:
        self.delete_calls.append((symbol, list(timestamps)))
        return len(timestamps)

    def close(self) -> None:
        return None


def test_spike_and_reversal_flagged() -> None:
    # Upward +100% spike on 2026-05-01 undone by -50% on 2026-05-04
    up_df = _make_ohlcv_df(
        ["2026-04-30", "2026-05-01", "2026-05-04", "2026-05-05"],
        [1500.0, 3000.0, 1500.0, 1510.0],
        symbol="TECHM",
    )
    glitches = find_reversal_glitches(up_df)
    assert len(glitches) == 1
    assert glitches["trade_date"].iloc[0] == date(2026, 5, 1)
    assert glitches["symbol"].iloc[0] == "TECHM"

    vr = validate_no_reversal_glitch(up_df)
    assert isinstance(vr, ValidationResult)
    assert vr.passed is False
    assert "TECHM@2026-05-01" in vr.details

    # Downward -50% glitch on 2026-05-28 undone by +100% on 2026-05-29
    down_df = _make_ohlcv_df(
        ["2026-05-27", "2026-05-28", "2026-05-29", "2026-06-01"],
        [1500.0, 750.0, 1500.0, 1505.0],
        symbol="TECHM",
    )
    down_glitches = find_reversal_glitches(down_df)
    assert len(down_glitches) == 1
    assert down_glitches["trade_date"].iloc[0] == date(2026, 5, 28)

    # Multi-symbol frame must compute returns per symbol (no boundary glitch)
    clean_other = _make_ohlcv_df(
        ["2026-04-30", "2026-05-01", "2026-05-04"],
        [2900.0, 2910.0, 2920.0],
        symbol="RELIANCE",
    )
    combined = pd.concat([clean_other, up_df], ignore_index=True)
    combined_glitches = find_reversal_glitches(combined)
    assert len(combined_glitches) == 1
    assert combined_glitches["symbol"].iloc[0] == "TECHM"


def test_crash_that_stays_down_not_flagged() -> None:
    # -25% crash that stays down
    df_25 = _make_ohlcv_df(
        ["2026-05-04", "2026-05-05", "2026-05-06", "2026-05-07"],
        [1000.0, 750.0, 750.0, 760.0],
    )
    assert find_reversal_glitches(df_25).empty
    assert validate_no_reversal_glitch(df_25).passed is True

    # Even a -35% crash (>= 30%) that stays down is real and must not be flagged
    df_35 = _make_ohlcv_df(
        ["2026-05-04", "2026-05-05", "2026-05-06", "2026-05-07"],
        [1000.0, 650.0, 650.0, 655.0],
    )
    assert find_reversal_glitches(df_35).empty
    assert validate_no_reversal_glitch(df_35).passed is True


def test_partial_giveback_not_flagged() -> None:
    # +44% rally followed by -10% partial giveback -> net 2d = +29.6% (> tol=0.05)
    df = _make_ohlcv_df(
        ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"],
        [100.0, 144.0, 129.6, 130.0],
    )
    assert find_reversal_glitches(df).empty
    assert validate_no_reversal_glitch(df).passed is True


def test_empty_and_single_row_do_not_crash() -> None:
    empty_plain = pd.DataFrame()
    empty_schema = pd.DataFrame(columns=["symbol", "timestamp", "close"])
    single_row = _make_ohlcv_df(["2026-05-01"], [1500.0])
    two_rows = _make_ohlcv_df(["2026-05-01", "2026-05-04"], [1500.0, 3000.0])
    no_close = pd.DataFrame({"symbol": ["TECHM"], "timestamp": ["2026-05-01"]})

    for bad_input in (None, empty_plain, empty_schema, single_row, two_rows):
        res = find_reversal_glitches(bad_input)  # type: ignore[arg-type]
        assert isinstance(res, pd.DataFrame)
        assert res.empty
        vr = validate_no_reversal_glitch(bad_input)  # type: ignore[arg-type]
        assert isinstance(vr, ValidationResult)

    assert find_reversal_glitches(no_close).empty
    vr_missing = validate_no_reversal_glitch(no_close)
    assert isinstance(vr_missing, ValidationResult)
    assert vr_missing.passed is False


def test_repair_dry_run_writes_nothing() -> None:
    dates = ["2026-04-30", "2026-05-01", "2026-05-04", "2026-05-05"]
    db_df = _make_ohlcv_df(dates, [1500.0, 3000.0, 1500.0, 1510.0], symbol="TECHM")
    clean_fresh_raw = _make_yf_raw_df(dates, [1500.0, 1505.0, 1500.0, 1510.0])

    # 1. Dry run with clean fresh differing from DB -> writes nothing
    store = _FakeStore(db_df)
    res_dry = repair_symbol(
        "TECHM",
        "2026-01-01",
        apply=False,
        store=store,
        fetch_fn=lambda _t, _s: clean_fresh_raw,
    )
    assert store.upsert_calls == []
    assert store.delete_calls == []
    assert res_dry["upserted"] == 0
    assert res_dry["deleted"] == 0
    assert len(res_dry["diffs"]) == 1
    assert res_dry["diffs"]["trade_date"].iloc[0] == date(2026, 5, 1)

    # 2. Apply with clean fresh -> upserts changed row
    store_apply = _FakeStore(db_df)
    res_apply = repair_symbol(
        "TECHM",
        "2026-01-01",
        apply=True,
        store=store_apply,
        fetch_fn=lambda _t, _s: clean_fresh_raw,
    )
    assert len(store_apply.upsert_calls) == 1
    assert len(store_apply.upsert_calls[0]) == 1
    assert float(store_apply.upsert_calls[0]["close"].iloc[0]) == 1505.0
    assert res_apply["upserted"] == 1

    # 3. Bad source with --apply (without --drop-bad-days) -> refuses to write
    bad_fresh_raw = _make_yf_raw_df(dates, [1500.0, 3000.0, 1500.0, 1510.0])
    store_bad = _FakeStore(db_df)
    res_refused = repair_symbol(
        "TECHM",
        "2026-01-01",
        apply=True,
        drop_bad_days=False,
        store=store_bad,
        fetch_fn=lambda _t, _s: bad_fresh_raw,
    )
    assert res_refused["refused"] is True
    assert res_refused["exit_code"] == 1
    assert store_bad.upsert_calls == []
    assert store_bad.delete_calls == []

    # 4. Bad source with --drop-bad-days WITHOUT --apply -> prints what WOULD delete, deletes nothing
    store_drop_dry = _FakeStore(db_df)
    res_drop_dry = repair_symbol(
        "TECHM",
        "2026-01-01",
        apply=False,
        drop_bad_days=True,
        store=store_drop_dry,
        fetch_fn=lambda _t, _s: bad_fresh_raw,
    )
    assert store_drop_dry.upsert_calls == []
    assert store_drop_dry.delete_calls == []
    assert "WOULD delete" in res_drop_dry["report"]
    assert "2026-05-01" in res_drop_dry["report"]

    # 5. Bad source with --drop-bad-days --apply -> deletes ONLY spike day (2026-05-01)
    store_drop_apply = _FakeStore(db_df)
    res_drop_apply = repair_symbol(
        "TECHM",
        "2026-01-01",
        apply=True,
        drop_bad_days=True,
        store=store_drop_apply,
        fetch_fn=lambda _t, _s: bad_fresh_raw,
    )
    assert store_drop_apply.upsert_calls == []
    assert len(store_drop_apply.delete_calls) == 1
    sym_del, ts_del = store_drop_apply.delete_calls[0]
    assert sym_del == "TECHM"
    assert len(ts_del) == 1
    assert pd.Timestamp(ts_del[0]).tz_convert("Asia/Kolkata").date() == date(2026, 5, 1)
    assert res_drop_apply["deleted"] == 1

    # 6. Clean symbol (RELIANCE, no differences) -> "no differences", writes nothing
    rel_db = _make_ohlcv_df(dates, [2900.0, 2910.0, 2920.0, 2930.0], symbol="RELIANCE")
    rel_fresh = _make_yf_raw_df(dates, [2900.0, 2910.0, 2920.0, 2930.0])
    store_rel = _FakeStore(rel_db)
    res_rel = repair_symbol(
        "RELIANCE",
        "2026-01-01",
        apply=False,
        store=store_rel,
        fetch_fn=lambda _t, _s: rel_fresh,
    )
    assert "no differences" in res_rel["report"].lower()
    assert store_rel.upsert_calls == []
    assert store_rel.delete_calls == []


def test_audit_report_includes_reversal_glitches() -> None:
    bad_df = _make_ohlcv_df(
        ["2026-04-30", "2026-05-01", "2026-05-04", "2026-05-05"],
        [1500.0, 3000.0, 1500.0, 1510.0],
        symbol="TECHM",
    )
    clean_df = _make_ohlcv_df(
        ["2026-04-30", "2026-05-01", "2026-05-04", "2026-05-05"],
        [2900.0, 2910.0, 2920.0, 2930.0],
        symbol="RELIANCE",
    )
    audits = [
        audit_symbol_ohlcv("TECHM", bad_df),
        audit_symbol_ohlcv("RELIANCE", clean_df),
    ]
    verdict: dict[str, Any] = {
        "passed": True,
        "meeting_cutoff": 2,
        "total_symbols": 2,
        "coverage": 1.0,
        "min_coverage": 0.9,
        "cutoff_date": date(2017, 6, 30),
    }
    report = format_audit_report(audits, {"exists": False}, verdict)
    assert "## Reversal Glitches" in report
    assert "| TECHM | 2026-05-01 |" in report

    clean_report = format_audit_report([audit_symbol_ohlcv("RELIANCE", clean_df)], {"exists": False}, verdict)
    assert "## Reversal Glitches\nNone detected." in clean_report
