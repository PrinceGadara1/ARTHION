"""
tests/test_data_status.py

Mocked, offline unit tests for src/sync/status.py and main.py data-status CLI.
No network, no live databases, and no real Chroma index.
"""

from __future__ import annotations

import ast
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

import main as main_module
from src.sync import status as ds

IST = ZoneInfo("Asia/Kolkata")
HOLIDAYS_2026 = frozenset(
    {
        "2026-10-02",
        "2026-10-20",
        "2026-11-10",
        "2026-11-24",
        "2026-12-25",
    }
)


class _FakeResult:
    def __init__(self, rows: list[tuple] | None = None, scalar_value=None):
        self._rows = list(rows or [])
        self._scalar = scalar_value

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None

    def scalar(self):
        if self._scalar is not None:
            return self._scalar
        return self._rows[0][0] if self._rows and self._rows[0] else None


class _FakeConn:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, stmt, params=None):
        return self._handler(str(stmt), params or {})


class _FakeEngine:
    def __init__(self, handler):
        self._handler = handler

    def connect(self):
        return _FakeConn(self._handler)


class _FakeMongoCursor(list):
    pass


class _FakeMongoCollection:
    def __init__(self, docs=None, error: Exception | None = None):
        self._docs = list(docs or [])
        self._error = error

    def find(self, filt, proj):
        if self._error is not None:
            raise self._error
        return _FakeMongoCursor(self._docs)


class _FakeMongoClient:
    def __init__(self, docs=None, error: Exception | None = None):
        self._coll = _FakeMongoCollection(docs=docs, error=error)
        self.closed = False

    def __getitem__(self, db_name: str):
        return {"news_articles": self._coll}

    def close(self):
        self.closed = True


def _write_chroma_db(
    chroma_dir: Path,
    collection_name: str,
    dates: list[int],
    *,
    use_ts_only: bool = False,
) -> None:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    db_path = chroma_dir / "chroma.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
            CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT);
            CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT);
            CREATE TABLE embedding_metadata (
                id INTEGER, key TEXT, string_value TEXT, int_value INTEGER, float_value REAL
            );
            """
        )
        conn.execute("INSERT INTO collections VALUES ('col-1', ?)", (collection_name,))
        conn.execute("INSERT INTO segments VALUES ('seg-1', 'col-1')")
        for idx, yyyymmdd in enumerate(dates, start=1):
            conn.execute("INSERT INTO embeddings VALUES (?, 'seg-1')", (idx,))
            if use_ts_only:
                d = date.fromisoformat(f"{yyyymmdd:08d}")
                epoch = int(datetime(d.year, d.month, d.day, 10, 0, tzinfo=IST).timestamp())
                conn.execute(
                    "INSERT INTO embedding_metadata VALUES (?, 'published_ts', NULL, ?, NULL)",
                    (idx, epoch),
                )
            else:
                conn.execute(
                    "INSERT INTO embedding_metadata VALUES (?, 'published_date', NULL, ?, NULL)",
                    (idx, yyyymmdd),
                )
        conn.commit()
    finally:
        conn.close()


def _write_index_csv(path: Path, dates: list[date]) -> None:
    lines = ["trade_date,close"] + [f"{d.isoformat()},24500.0" for d in dates]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _full_pg_handler(
    expected_days: list[date],
    *,
    symbols: tuple[str, ...] = ("RELIANCE", "TCS"),
    ohlcv_override: dict[str, tuple[date, int, list[date]]] | None = None,
    dup_rows: list[tuple[str, date, int]] | None = None,
    newest_date: date | None = None,
):
    newest = expected_days[-1] if newest_date is None else newest_date
    ohlcv_override = ohlcv_override or {}
    dup_rows = dup_rows or []

    def handler(sql: str, params: dict):
        if "FROM ohlcv" in sql:
            if "HAVING COUNT(*) > 1" in sql:
                return _FakeResult(dup_rows)
            if "MAX(" in sql:
                rows = []
                for sym in symbols:
                    if sym in ohlcv_override:
                        n_dt, total, _ = ohlcv_override[sym]
                        if total > 0:
                            rows.append((sym, n_dt, total))
                    else:
                        rows.append((sym, newest, 1000))
                return _FakeResult(rows)
            rows = []
            for sym in symbols:
                if sym in ohlcv_override:
                    _, total, dates = ohlcv_override[sym]
                    if total > 0:
                        rows.extend((sym, d) for d in dates)
                else:
                    rows.extend((sym, d) for d in expected_days)
            return _FakeResult(rows)

        if "FROM technical_indicators" in sql:
            if "MAX(" in sql:
                return _FakeResult([(sym, newest) for sym in symbols])
            return _FakeResult([(d,) for d in expected_days])

        if "FROM fii_dii_flows" in sql:
            if "MAX(" in sql:
                return _FakeResult([(newest, 500)])
            return _FakeResult([(d,) for d in expected_days])

        if "FROM macro_daily" in sql:
            macro_series = ("SPX", "INDIAVIX", "USDINR", "BRENT")
            if "MAX(" in sql:
                return _FakeResult([(ser, newest, 400) for ser in macro_series])
            return _FakeResult([(ser, d) for ser in macro_series for d in expected_days])

        if "FROM fundamentals" in sql:
            return _FakeResult([(2, newest, newest - timedelta(days=2), 0, 0, 0, 1, 0, 2)])

        if "FROM daily_sentiment" in sql:
            if "MAX(" in sql:
                return _FakeResult([(newest, 120)])
            if "COUNT(DISTINCT symbol)" in sql:
                return _FakeResult([(2,)], scalar_value=2)
            return _FakeResult([(d,) for d in expected_days])

        if "FROM trading_signals" in sql:
            if "MAX(" in sql:
                return _FakeResult([(newest, 200)])
            if "COUNT(DISTINCT symbol)" in sql:
                return _FakeResult([(2,)], scalar_value=2)
            return _FakeResult([(d,) for d in expected_days])

        if "FROM price_predictions" in sql:
            if "MAX(" in sql:
                return _FakeResult([(newest, 300, "lstm,xgboost")])
            if "COUNT(DISTINCT symbol)" in sql:
                return _FakeResult([(2,)], scalar_value=2)
            return _FakeResult([(d,) for d in expected_days])

        if "FROM nifty_predictions" in sql:
            if "MAX(" in sql:
                return _FakeResult([(newest, 150, 140)])
            return _FakeResult([(d,) for d in expected_days])

        if "FROM stock_analysis" in sql:
            if "MAX(trade_date)" in sql:
                return _FakeResult([(newest, newest, 40, 35, 3, 2)])
            if "WHERE trade_date = :newest_date" in sql:
                return _FakeResult([(10, 1, 0)])
            return _FakeResult([(d,) for d in expected_days])

        raise AssertionError(f"Unexpected SQL in fake engine: {sql}")

    return _FakeEngine(handler)


# ---------------------------------------------------------------------------
# Calendar & clock-isolation tests
# ---------------------------------------------------------------------------
def test_status_module_never_reads_system_clock():
    source = Path(ds.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned = {("datetime", "now"), ("date", "today"), ("time", "time"), ("Timestamp", "now")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = getattr(node.func.value, "id", None)
            assert (owner, node.func.attr) not in banned, (
                f"Clock call {owner}.{node.func.attr} found in src/sync/status.py"
            )


def test_resolve_expected_date_before_and_after_1600_ist():
    # Tuesday 2026-12-22 10:52 IST -> Monday 2026-12-21
    ref, exp = ds.resolve_expected_date(
        datetime(2026, 12, 22, 10, 52, tzinfo=IST),
        holidays=HOLIDAYS_2026,
    )
    assert ref == date(2026, 12, 22)
    assert exp == date(2026, 12, 21)

    # Tuesday 2026-12-22 16:00 IST -> Tuesday 2026-12-22
    ref, exp = ds.resolve_expected_date(
        datetime(2026, 12, 22, 16, 0, tzinfo=IST),
        holidays=HOLIDAYS_2026,
    )
    assert ref == date(2026, 12, 22)
    assert exp == date(2026, 12, 22)


def test_resolve_expected_date_skips_weekend_and_holiday():
    # Monday 2026-12-28 09:00 IST -> skips weekend + Friday 2026-12-25 Christmas -> 2026-12-24
    _, exp = ds.resolve_expected_date(
        datetime(2026, 12, 28, 9, 0, tzinfo=IST),
        holidays=HOLIDAYS_2026,
    )
    assert exp == date(2026, 12, 24)

    # Explicit --as-of on Christmas -> 2026-12-24
    ref, exp = ds.resolve_expected_date(
        datetime(2026, 12, 22, 10, 52, tzinfo=IST),
        as_of=date(2026, 12, 25),
        holidays=HOLIDAYS_2026,
    )
    assert ref == date(2026, 12, 25)
    assert exp == date(2026, 12, 24)


# ---------------------------------------------------------------------------
# Individual dataset checks
# ---------------------------------------------------------------------------
def test_check_ohlcv_detects_ok_gap_duplicate_stale_empty_and_history_start():
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)

    engine = _full_pg_handler(
        days,
        symbols=("RELIANCE", "GAPSYM", "DUPSYM", "STALESYM", "LTIM", "TMPV"),
        ohlcv_override={
            "GAPSYM": (exp, 500, days[:-2] + [days[-1]]),
            "DUPSYM": (exp, 501, days),
            "STALESYM": (days[-2], 499, days[:-1]),
            "LTIM": (exp, 0, []),
            "TMPV": (exp, 20, [d for d in days if d >= days[-10]]),
        },
        dup_rows=[("DUPSYM", days[-3], 2)],
    )
    rows = ds.check_ohlcv(
        engine,
        exp,
        days,
        symbols=("RELIANCE", "GAPSYM", "DUPSYM", "STALESYM", "LTIM", "TMPV"),
        symbol_history_start={"TMPV": days[-10].isoformat()},
    )
    by_name = {r.name: r for r in rows}

    assert by_name["ohlcv:RELIANCE"].status == ds.STATUS_OK
    assert by_name["ohlcv:RELIANCE"].gaps_60d == 0

    assert by_name["ohlcv:GAPSYM"].status == ds.STATUS_GAP
    assert by_name["ohlcv:GAPSYM"].gaps_60d == 1

    assert by_name["ohlcv:DUPSYM"].status == ds.STATUS_GAP
    assert "dup_ist_dates=1" in by_name["ohlcv:DUPSYM"].detail

    assert by_name["ohlcv:STALESYM"].status == ds.STATUS_STALE
    assert by_name["ohlcv:LTIM"].status == ds.STATUS_EMPTY

    assert by_name["ohlcv:TMPV"].status == ds.STATUS_OK
    assert by_name["ohlcv:TMPV"].gaps_60d == 0


def test_check_nifty_index_variants(tmp_path: Path):
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)

    missing = ds.check_nifty_index(tmp_path / "missing.csv", exp, days)
    assert missing.status == ds.STATUS_EMPTY

    ok_csv = tmp_path / "ok.csv"
    _write_index_csv(ok_csv, days)
    ok_res = ds.check_nifty_index(ok_csv, exp, days)
    assert ok_res.status == ds.STATUS_OK
    assert ok_res.gaps_60d == 0

    stale_csv = tmp_path / "stale.csv"
    _write_index_csv(stale_csv, days[:-1])
    stale_res = ds.check_nifty_index(stale_csv, exp, days)
    assert stale_res.status == ds.STATUS_STALE

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    err_res = ds._safe_single_check(
        "nifty50_index.csv",
        exp,
        lambda: ds.check_nifty_index(bad_csv, exp, days),
        critical=True,
    )
    assert err_res.status == ds.STATUS_ERROR


def test_check_mongo_news_counts_per_day_and_unscored():
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)
    docs = []
    for d in days:
        docs.append(
            {
                "published_ist": datetime(d.year, d.month, d.day, 12, 0, tzinfo=IST),
                "sentiment": {"finbert": {"score": 0.2}, "vader": {"compound": 0.1}},
            }
        )
    # Extra doc on newest day with missing sentiment and string published_ist
    docs.append({"published_ist": f"{exp.isoformat()}T14:30:00+05:30", "sentiment": None})
    # Partially scored doc (vader only)
    docs.append(
        {
            "published_ist": f"{exp.isoformat()}T15:00:00+05:30",
            "sentiment": {"vader": {"compound": -0.2}},
        }
    )
    fake_client = _FakeMongoClient(docs=docs)

    res = ds.check_mongo_news(
        exp,
        days,
        client_factory=lambda *a, **kw: fake_client,
    )
    assert fake_client.closed is True
    assert res.status == ds.STATUS_OK
    assert res.newest_date == exp
    assert res.gaps_60d == 0
    assert f"docs={len(docs)}" in res.detail
    assert "latest_cnt=3" in res.detail
    assert "unscored=1" in res.detail
    assert "no_fb=2,no_vd=1" in res.detail


def test_check_mongo_news_falls_back_to_published_at_utc():
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)
    # Naive UTC 2026-12-20 20:00 == IST 2026-12-21 01:30
    docs = [
        {
            "published_at": datetime(2026, 12, 20, 20, 0),
            "sentiment": {"finbert": {"score": 0.1}, "vader": {"compound": 0.1}},
        }
    ]
    fake_client = _FakeMongoClient(docs=docs)
    res = ds.check_mongo_news(exp, days, client_factory=lambda *a, **kw: fake_client)
    assert res.newest_date == date(2026, 12, 21)
    assert res.status == ds.STATUS_GAP
    assert "field=published_at(1)" in res.detail


def test_check_chroma_read_only_variants(tmp_path: Path):
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)

    missing = ds.check_chroma(tmp_path / "none", "news_chunks", exp, days)
    assert missing.status == ds.STATUS_EMPTY

    chroma_dir = tmp_path / "chroma"
    _write_chroma_db(
        chroma_dir,
        "news_chunks",
        [int(d.strftime("%Y%m%d")) for d in days],
    )
    ok_res = ds.check_chroma(chroma_dir, "news_chunks", exp, days)
    assert ok_res.status == ds.STATUS_OK
    assert ok_res.newest_date == exp
    assert ok_res.gaps_60d == 0
    assert "chunks=60" in ok_res.detail

    ts_dir = tmp_path / "chroma_ts"
    _write_chroma_db(
        ts_dir,
        "news_chunks",
        [int(d.strftime("%Y%m%d")) for d in days[:-1]],
        use_ts_only=True,
    )
    stale_res = ds.check_chroma(ts_dir, "news_chunks", exp, days)
    assert stale_res.status == ds.STATUS_STALE


def test_check_fundamentals_and_stock_analysis():
    ref = date(2026, 12, 22)
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)

    def handler(sql: str, params: dict):
        if "FROM fundamentals" in sql:
            return _FakeResult([(2, exp, exp - timedelta(days=3), 1, 0, 0, 2, 0, 1)])
        if "FROM stock_analysis" in sql:
            if "MAX(trade_date)" in sql:
                # newest overall is exp, but newest ok is exp - 1 trading day
                return _FakeResult([(exp, days[-2], 10, 8, 2, 0)])
            if "WHERE trade_date = :newest_date" in sql:
                return _FakeResult([(0, 2, 0)])
            return _FakeResult([(d,) for d in days[:-1]])
        raise AssertionError(sql)

    eng = _FakeEngine(handler)
    fund = ds.check_fundamentals(eng, exp, ref, symbols=("RELIANCE", "TCS"))
    assert fund.status == ds.STATUS_OK
    assert "age=1..4d" in fund.detail
    assert "nulls(pe=1,pb=0,mcap=0,roe=2,de=0,rev=1)" in fund.detail

    sa = ds.check_stock_analysis(eng, exp, days)
    assert sa.status == ds.STATUS_STALE
    assert "total(ok=8,failed=2,skipped=0)" in sa.detail
    assert "latest(ok=0,failed=2,skipped=0)" in sa.detail


def test_check_next_year_holidays():
    assert ds.check_next_year_holidays(date(2026, 12, 22), holidays=HOLIDAYS_2026).status == ds.STATUS_EMPTY
    with_2027 = HOLIDAYS_2026 | {"2027-01-26", "2027-08-15"}
    res = ds.check_next_year_holidays(date(2026, 12, 22), holidays=with_2027)
    assert res.status == ds.STATUS_OK
    assert res.newest_date == date(2027, 8, 15)
    assert "loaded=2" in res.detail


# ---------------------------------------------------------------------------
# Integration / break-it / exit code tests
# ---------------------------------------------------------------------------
def test_collect_data_status_mongo_down_still_reports_others(tmp_path: Path):
    now = datetime(2026, 12, 22, 10, 52, tzinfo=IST)
    exp = date(2026, 12, 21)
    days = ds.recent_trading_days(exp, 60, holidays=HOLIDAYS_2026)

    index_csv = tmp_path / "nifty50_index.csv"
    _write_index_csv(index_csv, days)
    chroma_dir = tmp_path / "chroma"
    _write_chroma_db(chroma_dir, "news_chunks", [int(d.strftime("%Y%m%d")) for d in days])

    engine = _full_pg_handler(days, symbols=("RELIANCE", "TCS"))
    _, got_exp, rows = ds.collect_data_status(
        now_ist=now,
        engine=engine,
        mongo_client_factory=lambda *a, **kw: _FakeMongoClient(
            error=ConnectionError("mongo down")
        ),
        index_path=index_csv,
        chroma_dir=chroma_dir,
        chroma_collection="news_chunks",
        holidays=HOLIDAYS_2026,
        symbols=("RELIANCE", "TCS"),
        symbol_history_start={},
    )
    assert got_exp == exp
    by_name = {r.name: r for r in rows}
    assert by_name["mongo:news_articles"].status == ds.STATUS_ERROR
    assert "mongo down" in by_name["mongo:news_articles"].detail
    assert by_name["ohlcv:RELIANCE"].status == ds.STATUS_OK
    assert by_name["nifty50_index.csv"].status == ds.STATUS_OK
    assert by_name["fii_dii_flows"].status == ds.STATUS_OK
    assert by_name["price_predictions"].status == ds.STATUS_OK
    assert by_name["nifty_predictions"].status == ds.STATUS_OK
    assert by_name["chroma:news_chunks"].status == ds.STATUS_OK
    assert by_name["nse_holidays:2027"].status == ds.STATUS_EMPTY
    assert ds.exit_code_for_status(rows) == 0


def test_collect_data_status_as_of_one_week_ahead_marks_daily_stale(tmp_path: Path):
    now = datetime(2026, 12, 22, 10, 52, tzinfo=IST)
    data_exp = date(2026, 12, 21)
    days = ds.recent_trading_days(data_exp, 60, holidays=HOLIDAYS_2026)

    index_csv = tmp_path / "nifty50_index.csv"
    _write_index_csv(index_csv, days)
    chroma_dir = tmp_path / "chroma"
    _write_chroma_db(chroma_dir, "news_chunks", [int(d.strftime("%Y%m%d")) for d in days])

    engine = _full_pg_handler(days, symbols=("RELIANCE", "TCS"), newest_date=data_exp)
    _, got_exp, rows = ds.collect_data_status(
        now_ist=now,
        as_of=date(2026, 12, 29),
        engine=engine,
        mongo_client_factory=lambda *a, **kw: _FakeMongoClient(
            docs=[{"published_ist": f"{data_exp.isoformat()}T12:00:00+05:30", "sentiment": None}]
        ),
        index_path=index_csv,
        chroma_dir=chroma_dir,
        chroma_collection="news_chunks",
        holidays=HOLIDAYS_2026,
        symbols=("RELIANCE", "TCS"),
        symbol_history_start={},
    )
    assert got_exp == date(2026, 12, 29)
    by_name = {r.name: r for r in rows}
    for name in (
        "ohlcv:RELIANCE",
        "technical_indicators",
        "nifty50_index.csv",
        "fii_dii_flows",
        "macro_daily:SPX",
        "fundamentals",
        "mongo:news_articles",
        "daily_sentiment",
        "chroma:news_chunks",
        "trading_signals",
        "price_predictions",
        "nifty_predictions",
        "stock_analysis",
    ):
        assert by_name[name].status == ds.STATUS_STALE, f"expected STALE for {name}"
    assert ds.exit_code_for_status(rows) == 1


@pytest.mark.parametrize(
    "stale_name",
    [
        "ohlcv:RELIANCE",
        "nifty50_index.csv",
        "fii_dii_flows",
        "price_predictions",
        "nifty_predictions",
    ],
)
def test_exit_code_1_only_when_critical_datasets_stale(stale_name: str):
    exp = date(2026, 12, 21)
    rows = [
        ds.DatasetStatus("ohlcv:RELIANCE", exp, exp, 0, ds.STATUS_OK, critical=True),
        ds.DatasetStatus("ohlcv:LTIM", None, exp, None, ds.STATUS_EMPTY, critical=True),
        ds.DatasetStatus("nifty50_index.csv", exp, exp, 0, ds.STATUS_OK, critical=True),
        ds.DatasetStatus("fii_dii_flows", exp, exp, 0, ds.STATUS_OK, critical=True),
        ds.DatasetStatus("price_predictions", exp, exp, 0, ds.STATUS_OK, critical=True),
        ds.DatasetStatus("nifty_predictions", exp, exp, 0, ds.STATUS_OK, critical=True),
        ds.DatasetStatus("mongo:news_articles", None, exp, None, ds.STATUS_ERROR, critical=False),
        ds.DatasetStatus("trading_signals", exp - timedelta(days=1), exp, 1, ds.STATUS_STALE, critical=False),
    ]
    assert ds.exit_code_for_status(rows) == 0

    updated = [
        ds.DatasetStatus(r.name, r.newest_date, r.expected_date, r.gaps_60d, ds.STATUS_STALE, critical=r.critical)
        if r.name == stale_name
        else r
        for r in rows
    ]
    assert ds.exit_code_for_status(updated) == 1


def test_main_cmd_data_status_as_of_and_exit_code(capsys):
    fake_rows = [
        ds.DatasetStatus("fii_dii_flows", date(2026, 12, 21), date(2026, 12, 29), 5, ds.STATUS_STALE, critical=True),
    ]
    with (
        patch.object(sys, "argv", ["main.py", "data-status", "--as-of", "2026-12-29"]),
        patch("src.sync.status.collect_data_status", return_value=(date(2026, 12, 29), date(2026, 12, 29), fake_rows)) as mock_collect,
    ):
        with pytest.raises(SystemExit) as exc:
            main_module.cmd_data_status()
        assert exc.value.code == 1
        assert mock_collect.call_args.kwargs["as_of"] == date(2026, 12, 29)
    out = capsys.readouterr().out
    assert "fii_dii_flows" in out
    assert "STALE" in out
    assert "exit_code=1" in out
