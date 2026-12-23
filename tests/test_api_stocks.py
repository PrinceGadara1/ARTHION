"""
tests/test_api_stocks.py

API tests for GET /api/v1/stocks and GET /api/v1/stocks/{symbol} using
FastAPI dependency_overrides with a fake DataStore (no live DB required).
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from config.settings import API_PREFIX, API_STALE_DAYS, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_redis_client, get_store
from src.api.main import create_app
from src.api.services.stock_service import SIMILAR_CACHE_TTL_SECONDS, rank_similar
from src.database.data_store import DataStore

IST = ZoneInfo("Asia/Kolkata")


class _FakeStockStore:
    def __init__(
        self,
        *,
        latest_closes: pd.DataFrame | None = None,
        latest_signals: pd.DataFrame | None = None,
        ohlcv_by_symbol: dict[str, pd.DataFrame] | None = None,
        fundamentals_by_symbol: dict[str, pd.DataFrame] | None = None,
        indicators_by_symbol: dict[str, pd.DataFrame] | None = None,
        analysis_by_symbol: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self.calls: list[tuple[str, object]] = []
        self.closed = False
        self._latest_closes = latest_closes if latest_closes is not None else pd.DataFrame()
        self._latest_signals = latest_signals if latest_signals is not None else pd.DataFrame()
        self._ohlcv = ohlcv_by_symbol or {}
        self._fundamentals = fundamentals_by_symbol or {}
        self._indicators = indicators_by_symbol or {}
        self._analysis = analysis_by_symbol or {}

    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        self.calls.append(("get_latest_closes", symbols))
        return self._latest_closes

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append(("get_latest_signals", symbol))
        return self._latest_signals

    def get_ohlcv(self, symbols, start=None, end=None) -> pd.DataFrame:
        self.calls.append(("get_ohlcv", symbols))
        if isinstance(symbols, (list, tuple, set)):
            frames = [
                self._ohlcv[str(s).strip().upper().removesuffix(".NS")]
                for s in symbols
                if str(s).strip().upper().removesuffix(".NS") in self._ohlcv
            ]
            if not frames:
                return pd.DataFrame()
            df = pd.concat(frames, ignore_index=True)
            if start is not None and "timestamp" in df.columns:
                start_ts = pd.to_datetime(start, utc=True)
                df = df[pd.to_datetime(df["timestamp"], utc=True) >= start_ts]
            return df
        key = str(symbols).upper()
        return self._ohlcv.get(key, pd.DataFrame())

    def get_recent_ohlcv(self, symbol: str, limit: int) -> pd.DataFrame:
        self.calls.append(("get_recent_ohlcv", (symbol, limit)))
        key = str(symbol).strip().upper().removesuffix(".NS")
        df = self._ohlcv.get(key, pd.DataFrame())
        if df.empty or limit <= 0:
            return pd.DataFrame()
        return df.dropna(subset=["timestamp"]).sort_values("timestamp").tail(limit).reset_index(drop=True)

    def get_fundamentals(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append(("get_fundamentals", symbol))
        key = str(symbol).upper() if symbol else ""
        return self._fundamentals.get(key, pd.DataFrame())

    def get_latest_indicators(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append(("get_latest_indicators", symbol))
        key = str(symbol).upper() if symbol else ""
        return self._indicators.get(key, pd.DataFrame())

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append(("get_latest_analysis", symbol))
        key = str(symbol).upper() if symbol else ""
        return self._analysis.get(key, pd.DataFrame())

    def get_latest_ok_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append(("get_latest_ok_analysis", symbol))
        key = str(symbol).upper() if symbol else ""
        df = self._analysis.get(key, pd.DataFrame())
        if df.empty or "status" not in df.columns:
            return pd.DataFrame()
        ok_df = df[df["status"].astype(str).str.lower() == "ok"]
        if ok_df.empty:
            return pd.DataFrame()
        sort_cols = [c for c in ("trade_date", "created_at") if c in ok_df.columns]
        if sort_cols:
            ok_df = ok_df.sort_values(sort_cols, ascending=False)
        return ok_df.head(1).reset_index(drop=True)

    def close(self) -> None:
        self.closed = True


def _make_client(fake_store: _FakeStockStore, fake_redis: object | None = None) -> TestClient:
    app = create_app()

    def _override() -> Generator[_FakeStockStore, None, None]:
        try:
            yield fake_store
        finally:
            fake_store.close()

    app.dependency_overrides[get_store] = _override
    app.dependency_overrides[get_redis_client] = lambda: fake_redis
    return TestClient(app)


def test_list_stocks_bulk_no_n_plus_one_and_handles_missing_data() -> None:
    today_ist = datetime.now(IST).date()
    stale_date = today_ist - timedelta(days=API_STALE_DAYS + 3)

    closes_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "trade_date": today_ist,
                "close": Decimal("105.0"),
                "prev_close": Decimal("100.0"),
            },
            {
                "symbol": "TCS",
                "trade_date": stale_date,
                "close": 4000.0,
                "prev_close": float("nan"),
            },
        ]
    )
    signals_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "trade_date": today_ist,
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "BUY",
                "confidence": Decimal("0.72"),
                "risk_rating": "Medium",
            },
            {
                # Different horizon must be ignored
                "symbol": "RELIANCE",
                "trade_date": today_ist,
                "horizon_days": SIGNAL_HORIZON_DAYS + 10,
                "signal": "SELL",
                "confidence": Decimal("0.99"),
                "risk_rating": "High",
            },
            {
                "symbol": "TCS",
                "trade_date": stale_date,
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "HOLD",
                "confidence": float("nan"),
                "risk_rating": "Low",
            },
        ]
    )

    fake_store = _FakeStockStore(latest_closes=closes_df, latest_signals=signals_df)
    client = _make_client(fake_store)

    resp = client.get(f"{API_PREFIX}/stocks")
    assert resp.status_code == 200
    body = resp.json()

    assert body["count"] == 50
    assert len(body["stocks"]) == 50
    assert len(fake_store.calls) <= 3
    assert ("get_latest_signals", None) in fake_store.calls
    assert fake_store.closed is True

    by_sym = {item["symbol"]: item for item in body["stocks"]}

    rel = by_sym["RELIANCE"]
    assert rel["sector"] == "Energy"
    assert rel["close"] == 105.0 and isinstance(rel["close"], float)
    assert rel["day_change_pct"] == 5.0
    assert rel["signal"] == "BUY"
    assert rel["confidence"] == 0.72
    assert rel["risk_rating"] == "Medium"
    assert rel["as_of"] == today_ist.isoformat()
    assert rel["is_stale"] is False

    # NaN values become null; older than API_STALE_DAYS -> is_stale True
    tcs = by_sym["TCS"]
    assert tcs["day_change_pct"] is None
    assert tcs["confidence"] is None
    assert tcs["is_stale"] is True

    # Symbol with no data (e.g. JIOFIN) appears with nulls, never fake values
    jiofin = by_sym["JIOFIN"]
    assert jiofin["sector"] == "Financial Services"
    assert jiofin["close"] is None
    assert jiofin["day_change_pct"] is None
    assert jiofin["signal"] is None
    assert jiofin["confidence"] is None
    assert jiofin["risk_rating"] is None
    assert jiofin["as_of"] is None
    assert jiofin["is_stale"] is None


def test_list_stocks_staleness_flags_any_stale_component() -> None:
    today_ist = datetime.now(IST).date()
    fresh_date = today_ist
    stale_date = today_ist - timedelta(days=API_STALE_DAYS + 2)

    closes_df = pd.DataFrame(
        [
            # Fresh close + stale signal -> is_stale True
            {"symbol": "INFY", "trade_date": fresh_date, "close": 1900.0, "prev_close": 1880.0},
            # Stale close + fresh signal -> is_stale True
            {"symbol": "TCS", "trade_date": stale_date, "close": 4000.0, "prev_close": 3950.0},
            # Both fresh -> is_stale False
            {"symbol": "RELIANCE", "trade_date": fresh_date, "close": 1250.0, "prev_close": 1240.0},
            # Only fresh close -> is_stale False
            {"symbol": "HCLTECH", "trade_date": fresh_date, "close": 1800.0, "prev_close": 1780.0},
            # Only stale close -> is_stale True
            {"symbol": "HDFCBANK", "trade_date": stale_date, "close": 1700.0, "prev_close": 1690.0},
        ]
    )
    signals_df = pd.DataFrame(
        [
            {"symbol": "INFY", "trade_date": stale_date, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": 0.80, "risk_rating": "Low"},
            {"symbol": "TCS", "trade_date": fresh_date, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": 0.85, "risk_rating": "Low"},
            {"symbol": "RELIANCE", "trade_date": fresh_date, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "HOLD", "confidence": 0.70, "risk_rating": "Medium"},
            # Only fresh signal -> is_stale False
            {"symbol": "SBIN", "trade_date": fresh_date, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": 0.75, "risk_rating": "Medium"},
            # Only stale signal -> is_stale True
            {"symbol": "ICICIBANK", "trade_date": stale_date, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "SELL", "confidence": 0.65, "risk_rating": "Medium"},
        ]
    )

    client = _make_client(_FakeStockStore(latest_closes=closes_df, latest_signals=signals_df))
    resp = client.get(f"{API_PREFIX}/stocks")
    assert resp.status_code == 200
    by_sym = {item["symbol"]: item for item in resp.json()["stocks"]}

    assert by_sym["INFY"]["as_of"] == fresh_date.isoformat()
    assert by_sym["INFY"]["is_stale"] is True

    assert by_sym["TCS"]["as_of"] == fresh_date.isoformat()
    assert by_sym["TCS"]["is_stale"] is True

    assert by_sym["RELIANCE"]["as_of"] == fresh_date.isoformat()
    assert by_sym["RELIANCE"]["is_stale"] is False

    assert by_sym["HCLTECH"]["is_stale"] is False
    assert by_sym["HDFCBANK"]["is_stale"] is True
    assert by_sym["SBIN"]["is_stale"] is False
    assert by_sym["ICICIBANK"]["is_stale"] is True

    # Both missing -> is_stale None
    assert by_sym["JIOFIN"]["as_of"] is None
    assert by_sym["JIOFIN"]["is_stale"] is None

    # Screener shares StockListItem staleness calculation
    scr_resp = client.get(f"{API_PREFIX}/screener?min_signal=BUY")
    assert scr_resp.status_code == 200
    scr_by_sym = {item["symbol"]: item for item in scr_resp.json()["stocks"]}
    assert scr_by_sym["INFY"]["is_stale"] is True
    assert scr_by_sym["TCS"]["is_stale"] is True
    assert scr_by_sym["SBIN"]["is_stale"] is False


def test_get_profile_ok_and_nan_coercion() -> None:
    ts_1 = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
    ts_2 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    ohlcv_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": ts_2,
                "open": Decimal("104"),
                "high": 106.0,
                "low": 103.0,
                "close": 105.0,
                "volume": 1000000,
                "vwap": float("nan"),
            },
            {
                "symbol": "RELIANCE",
                "timestamp": ts_1,
                "open": 99.0,
                "high": 101.0,
                "low": 98.0,
                "close": 100.0,
                "volume": 900000,
                "vwap": 99.5,
            },
        ]
    )
    fund_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "pe_ratio": Decimal("25.5"),
                "pb_ratio": float("nan"),
                "market_cap": 1800000000000,
                "roe": 0.14,
                "debt_equity": 0.4,
                "updated_at": pd.NaT,
            }
        ]
    )
    ind_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": ts_2,
                "sma_20": 102.0,
                "sma_50": 100.5,
                "sma_200": float("nan"),
                "rsi_14": Decimal("61.2"),
                "macd": 1.1,
                "macd_signal": 0.8,
                "macd_hist": 0.3,
                "bb_upper": 108.0,
                "bb_middle": 102.0,
                "bb_lower": 96.0,
            }
        ]
    )
    analysis_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 18),
                "prompt_version": "v1",
                "model": "gemini-3.5-flash-lite",
                "status": "ok",
                "stance": "BUY",
                "confidence_pct": Decimal("72.0"),
                "macro_context": "Stable crude.",
                "company_developments": "Strong retail growth.",
                "risk_adjusted_view": "Favorable 5-day setup.",
                "key_risks": ["Refining margin compression"],
                "cited_articles": [{"title": "Reliance update", "url": "https://example.com"}],
                "disclaimer": SEBI_DISCLAIMER,
                "created_at": ts_2,
            }
        ]
    )

    fake_store = _FakeStockStore(
        ohlcv_by_symbol={"RELIANCE": ohlcv_df},
        fundamentals_by_symbol={"RELIANCE": fund_df},
        indicators_by_symbol={"RELIANCE": ind_df},
        analysis_by_symbol={"RELIANCE": analysis_df},
    )
    client = _make_client(fake_store)

    resp = client.get(f"{API_PREFIX}/stocks/reliance.ns?days=30")
    assert resp.status_code == 200
    body = resp.json()

    assert body["symbol"] == "RELIANCE"
    assert body["sector"] == "Energy"
    assert len(body["ohlcv"]) == 2
    # Sorted ascending by timestamp; NaN vwap -> null; volume as float
    assert body["ohlcv"][0]["close"] == 100.0
    assert isinstance(body["ohlcv"][0]["volume"], float)
    assert body["ohlcv"][1]["vwap"] is None

    assert body["fundamentals"]["pe_ratio"] == 25.5
    assert body["fundamentals"]["pb_ratio"] is None
    assert body["fundamentals"]["revenue_growth"] is None
    assert body["fundamentals"]["week52_high"] is None
    assert body["fundamentals"]["week52_low"] is None
    assert body["fundamentals"]["week52_position"] is None
    assert body["fundamentals"]["updated_at"] is None

    assert body["technicals"]["sma_200"] is None
    assert body["technicals"]["rsi_14"] == 61.2

    assert body["analysis"] is not None
    assert body["analysis"]["status"] == "ok"
    assert body["analysis"]["stance"] == "BUY"
    assert body["disclaimer"] == SEBI_DISCLAIMER


def test_get_profile_hides_failed_analysis_and_handles_no_data_symbol() -> None:
    analysis_failed = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "trade_date": date(2026, 12, 18),
                "prompt_version": "v1",
                "status": "failed",
                "stance": "SELL",
            }
        ]
    )
    fake_store = _FakeStockStore(analysis_by_symbol={"TCS": analysis_failed})
    client = _make_client(fake_store)

    # Failed analysis must be suppressed (null)
    tcs_resp = client.get(f"{API_PREFIX}/stocks/TCS")
    assert tcs_resp.status_code == 200
    assert tcs_resp.json()["analysis"] is None
    assert tcs_resp.json()["disclaimer"] == SEBI_DISCLAIMER

    # Symbol with zero data (JIOFIN) returns valid empty profile
    jio_resp = client.get(f"{API_PREFIX}/stocks/JIOFIN")
    assert jio_resp.status_code == 200
    jio_body = jio_resp.json()
    assert jio_body["symbol"] == "JIOFIN"
    assert jio_body["sector"] == "Financial Services"
    assert jio_body["ohlcv"] == []
    assert jio_body["fundamentals"] is None
    assert jio_body["technicals"] is None
    assert jio_body["analysis"] is None
    assert jio_body["disclaimer"] == SEBI_DISCLAIMER


def test_get_profile_unknown_symbol_404_and_invalid_days_422() -> None:
    client = _make_client(_FakeStockStore())

    resp_404 = client.get(f"{API_PREFIX}/stocks/XYZZ")
    assert resp_404.status_code == 404
    assert resp_404.json() == {"error": "Stock XYZZ not found", "code": 404}

    resp_422 = client.get(f"{API_PREFIX}/stocks/RELIANCE?days=9999")
    assert resp_422.status_code == 422
    body_422 = resp_422.json()
    assert body_422["code"] == 422
    assert "750" in body_422["error"]


def test_get_stock_ohlcv_mastery_drill() -> None:
    ts_1 = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
    ts_2 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    ohlcv_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": ts_2,
                "open": 1245.0,
                "high": 1262.5,
                "low": 1240.0,
                "close": 1258.4,
                "volume": 6543210,
                "vwap": float("nan"),
            },
            {
                "symbol": "RELIANCE",
                "timestamp": ts_1,
                "open": 1230.0,
                "high": 1248.0,
                "low": 1228.0,
                "close": 1244.0,
                "volume": 5100000,
                "vwap": 1239.0,
            },
        ]
    )
    client = _make_client(_FakeStockStore(ohlcv_by_symbol={"RELIANCE": ohlcv_df}))

    resp = client.get(f"{API_PREFIX}/stocks/reliance.ns/ohlcv?days=30&interval=daily")
    assert resp.status_code == 200
    body = resp.json()
    assert body["symbol"] == "RELIANCE"
    assert body["interval"] == "daily"
    assert body["days"] == 30
    assert body["count"] == 2
    assert body["bars"][0]["close"] == 1244.0
    assert body["bars"][1]["vwap"] is None

    # Bad interval -> 422, bad days -> 422, unknown symbol -> 404
    assert client.get(f"{API_PREFIX}/stocks/RELIANCE/ohlcv?interval=hourly").status_code == 422
    assert client.get(f"{API_PREFIX}/stocks/RELIANCE/ohlcv?days=9999").status_code == 422
    assert client.get(f"{API_PREFIX}/stocks/XYZZ/ohlcv").status_code == 404

    # Empty symbol (JIOFIN) -> 200 with 0 bars
    empty_resp = client.get(f"{API_PREFIX}/stocks/JIOFIN/ohlcv")
    assert empty_resp.status_code == 200
    assert empty_resp.json()["count"] == 0
    assert empty_resp.json()["bars"] == []


def test_get_profile_newer_failed_or_skipped_never_hides_older_ok_analysis() -> None:
    # Newer trade_date failed (Dec 19) and newer prompt_version on same date skipped (Dec 18 v2),
    # while Dec 18 v1 (newer created_at) and Dec 17 v1 are ok.
    analysis_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 19),
                "prompt_version": "v1",
                "status": "failed",
                "stance": None,
                "created_at": datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
            },
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 18),
                "prompt_version": "v2",
                "status": "skipped",
                "stance": None,
                "created_at": datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc),
            },
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 18),
                "prompt_version": "v1_old",
                "model": "gemini-3.5-flash-lite",
                "status": "ok",
                "stance": "HOLD",
                "confidence_pct": Decimal("55.0"),
                "macro_context": "Older created_at on Dec 18.",
                "company_developments": "Steady.",
                "risk_adjusted_view": "Neutral.",
                "key_risks": ["Risk A"],
                "cited_articles": [],
                "disclaimer": SEBI_DISCLAIMER,
                "created_at": datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc),
            },
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 18),
                "prompt_version": "v1",
                "model": "gemini-3.5-flash-lite",
                "status": "ok",
                "stance": "BUY",
                "confidence_pct": Decimal("74.0"),
                "macro_context": "Newest created_at ok on Dec 18.",
                "company_developments": "Strong.",
                "risk_adjusted_view": "Constructive.",
                "key_risks": ["Risk B"],
                "cited_articles": [],
                "disclaimer": SEBI_DISCLAIMER,
                "created_at": datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc),
            },
            {
                "symbol": "RELIANCE",
                "trade_date": date(2026, 12, 17),
                "prompt_version": "v1",
                "model": "gemini-3.5-flash-lite",
                "status": "ok",
                "stance": "SELL",
                "confidence_pct": Decimal("60.0"),
                "macro_context": "Dec 17 ok.",
                "company_developments": "Soft.",
                "risk_adjusted_view": "Cautious.",
                "key_risks": ["Risk C"],
                "cited_articles": [],
                "disclaimer": SEBI_DISCLAIMER,
                "created_at": datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc),
            },
        ]
    )

    fake_store = _FakeStockStore(analysis_by_symbol={"RELIANCE": analysis_df})
    client = _make_client(fake_store)

    resp = client.get(f"{API_PREFIX}/stocks/RELIANCE")
    assert resp.status_code == 200
    body = resp.json()
    assert ("get_latest_ok_analysis", "RELIANCE") in fake_store.calls
    assert body["analysis"] is not None
    assert body["analysis"]["status"] == "ok"
    assert body["analysis"]["trade_date"] == "2026-12-18"
    assert body["analysis"]["prompt_version"] == "v1"
    assert body["analysis"]["stance"] == "BUY"
    assert body["analysis"]["macro_context"] == "Newest created_at ok on Dec 18."


def test_ohlcv_days_returns_last_n_trading_bars_independent_of_calendar_gaps() -> None:
    # 105 weekday-only bars stored at 18:30 UTC (IST midnight) in 2024, spanning weekends
    # and well over 2 years older than 2026-12-18.
    b_dates = pd.bdate_range("2024-01-02", periods=105, freq="B")
    timestamps = [
        datetime(d.year, d.month, d.day, 18, 30, tzinfo=timezone.utc) - timedelta(days=1)
        for d in b_dates
    ]
    ohlcv_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "timestamp": ts,
                "open": 3800.0 + idx,
                "high": 3810.0 + idx,
                "low": 3790.0 + idx,
                "close": 3805.0 + idx,
                "volume": 100000 + idx,
                "vwap": 3802.0 + idx,
            }
            for idx, ts in enumerate(timestamps)
        ]
    )

    client = _make_client(_FakeStockStore(ohlcv_by_symbol={"TCS": ohlcv_df}))

    # days=90 returns 90 actual bars (not ~63 weekday bars and not 0 due to 2024 dates)
    resp_90 = client.get(f"{API_PREFIX}/stocks/TCS/ohlcv?days=90")
    assert resp_90.status_code == 200
    body_90 = resp_90.json()
    assert body_90["days"] == 90
    assert body_90["count"] == 90
    assert len(body_90["bars"]) == 90
    # Strictly ascending and matches the newest 90 bars (indices 15..104)
    returned_ts = [bar["timestamp"] for bar in body_90["bars"]]
    assert returned_ts == sorted(returned_ts)
    assert body_90["bars"][0]["close"] == 3805.0 + 15
    assert body_90["bars"][-1]["close"] == 3805.0 + 104

    # Profile endpoint uses the exact same trading-bar count semantics
    prof_90 = client.get(f"{API_PREFIX}/stocks/TCS?days=90")
    assert prof_90.status_code == 200
    assert len(prof_90.json()["ohlcv"]) == 90
    assert prof_90.json()["ohlcv"][0]["close"] == 3805.0 + 15
    assert prof_90.json()["ohlcv"][-1]["close"] == 3805.0 + 104

    # days=1 returns the single latest bar even though it is years older than 24h
    resp_1 = client.get(f"{API_PREFIX}/stocks/TCS/ohlcv?days=1")
    assert resp_1.status_code == 200
    body_1 = resp_1.json()
    assert body_1["days"] == 1
    assert body_1["count"] == 1
    assert len(body_1["bars"]) == 1
    assert body_1["bars"][0]["close"] == 3805.0 + 104

    prof_1 = client.get(f"{API_PREFIX}/stocks/TCS?days=1")
    assert prof_1.status_code == 200
    assert len(prof_1.json()["ohlcv"]) == 1
    assert prof_1.json()["ohlcv"][0]["close"] == 3805.0 + 104

    # Requesting more bars than available (days=750 with 105 bars) returns all 105 bars
    resp_750 = client.get(f"{API_PREFIX}/stocks/TCS/ohlcv?days=750")
    assert resp_750.status_code == 200
    body_750 = resp_750.json()
    assert body_750["days"] == 750
    assert body_750["count"] == 105
    assert len(body_750["bars"]) == 105
    assert body_750["bars"][0]["close"] == 3805.0
    assert body_750["bars"][-1]["close"] == 3805.0 + 104


def test_datastore_get_recent_ohlcv_sql_limit_and_ordering() -> None:
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE ohlcv (
                    symbol TEXT,
                    timestamp TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    vwap REAL
                )
                """
            )
        )
        rows = [
            ("INFY", "2024-01-01T18:30:00+00:00", 100.0, 102.0, 99.0, 101.0, 1000, 100.5),
            ("INFY", "2024-01-02T18:30:00+00:00", 101.0, 103.0, 100.0, 102.0, 1100, 101.5),
            # Holiday / weekend gap
            ("INFY", "2024-01-07T18:30:00+00:00", 102.0, 105.0, 101.0, 104.0, 1200, 103.0),
            ("INFY", "2024-01-08T18:30:00+00:00", 104.0, 106.0, 103.0, 105.0, 1300, 104.5),
            ("TCS", "2024-01-09T18:30:00+00:00", 4000.0, 4010.0, 3990.0, 4005.0, 500, 4002.0),
        ]
        for sym, ts, o, h, l, c, v, vw in rows:
            conn.execute(
                text(
                    "INSERT INTO ohlcv VALUES (:s, :ts, :o, :h, :l, :c, :v, :vw)"
                ),
                {"s": sym, "ts": ts, "o": o, "h": h, "l": l, "c": c, "v": v, "vw": vw},
            )

    store = DataStore(engine=engine)
    try:
        df_2 = store.get_recent_ohlcv("infy.ns", 2)
        assert len(df_2) == 2
        assert list(df_2["close"]) == [104.0, 105.0]
        assert list(df_2["timestamp"]) == [
            "2024-01-07T18:30:00+00:00",
            "2024-01-08T18:30:00+00:00",
        ]

        df_1 = store.get_recent_ohlcv("INFY", 1)
        assert len(df_1) == 1
        assert df_1.iloc[0]["close"] == 105.0

        df_all = store.get_recent_ohlcv("INFY", 90)
        assert len(df_all) == 4
        assert list(df_all["close"]) == [101.0, 102.0, 104.0, 105.0]

        assert store.get_recent_ohlcv("INFY", 0).empty
        assert store.get_recent_ohlcv("", 10).empty
    finally:
        store.close()


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.get_calls: list[str] = []
        self.setex_calls: list[tuple[str, int]] = []

    def get(self, key: str) -> str | None:
        self.get_calls.append(key)
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value: str) -> bool:
        self.setex_calls.append((key, ttl))
        self.ttls[key] = ttl
        self.store[key] = value
        return True


def test_profile_fundamentals_revenue_growth_and_week52_range() -> None:
    # 100 daily bars: low starts at 100, high peaks at 200, final close is 175 -> pos = 0.75
    dates = pd.bdate_range("2026-06-01", periods=100, freq="B")
    ohlcv_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "timestamp": datetime(d.year, d.month, d.day, 10, 0, tzinfo=timezone.utc),
                "open": 150.0,
                "high": 200.0 if i == 40 else 160.0,
                "low": 100.0 if i == 10 else 140.0,
                "close": 175.0 if i == 99 else 150.0,
                "volume": 100000,
                "vwap": 150.0,
            }
            for i, d in enumerate(dates)
        ]
    )
    fund_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "pe_ratio": 28.0,
                "pb_ratio": 12.0,
                "market_cap": 15000000000000,
                "roe": 0.45,
                "debt_equity": 0.05,
                "revenue_growth": 0.1125,
                "updated_at": datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc),
            }
        ]
    )
    client = _make_client(
        _FakeStockStore(
            ohlcv_by_symbol={"TCS": ohlcv_df},
            fundamentals_by_symbol={"TCS": fund_df},
        )
    )

    resp = client.get(f"{API_PREFIX}/stocks/TCS?days=30")
    assert resp.status_code == 200
    body = resp.json()
    # Requested OHLCV window stays 30 bars while 52-week uses up to 252 bars
    assert len(body["ohlcv"]) == 30
    f = body["fundamentals"]
    assert f["revenue_growth"] == 0.1125
    assert f["week52_high"] == 200.0
    assert f["week52_low"] == 100.0
    assert f["week52_position"] == 0.75

    # Fewer than 60 bars -> 52-week fields are None
    short_client = _make_client(
        _FakeStockStore(
            ohlcv_by_symbol={"TCS": ohlcv_df.tail(59).reset_index(drop=True)},
            fundamentals_by_symbol={"TCS": fund_df},
        )
    )
    short_body = short_client.get(f"{API_PREFIX}/stocks/TCS?days=30").json()
    assert short_body["fundamentals"]["revenue_growth"] == 0.1125
    assert short_body["fundamentals"]["week52_high"] is None
    assert short_body["fundamentals"]["week52_low"] is None
    assert short_body["fundamentals"]["week52_position"] is None


def test_rank_similar_sector_bonus_and_min_overlap_skip() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=160, freq="B")
    base = rng.normal(0.0, 0.01, size=160)
    # Peer same-sector slightly lower raw corr than cross-sector, but +0.15 bonus lifts it first
    same_sec = base * 0.85 + rng.normal(0.0, 0.006, size=160)
    cross_sec = base * 0.90 + rng.normal(0.0, 0.005, size=160)
    short_peer = base.copy()
    short_peer[:50] = np.nan  # only 110 valid days < 120

    returns_df = pd.DataFrame(
        {
            "TCS": base,
            "INFY": same_sec,
            "HDFCBANK": cross_sec,
            "HCLTECH": short_peer,
        },
        index=dates,
    )
    sector_map = {
        "TCS": "IT",
        "INFY": "IT",
        "HCLTECH": "IT",
        "HDFCBANK": "Financial Services",
    }

    ranked = rank_similar(returns_df, sector_map, "TCS", limit=5)
    symbols = [r["symbol"] for r in ranked]
    # HCLTECH has only 110 overlapping days -> skipped without error
    assert "HCLTECH" not in symbols
    assert symbols == ["INFY", "HDFCBANK"]
    # Raw correlation stays honest (<= 1.0) and HDFCBANK has slightly higher raw corr
    by_sym = {r["symbol"]: r for r in ranked}
    assert by_sym["HDFCBANK"]["correlation"] > by_sym["INFY"]["correlation"]
    assert all(-1.0 <= r["correlation"] <= 1.0 for r in ranked)

    # Without sector bonus, higher raw correlation ranks first
    no_bonus = rank_similar(returns_df, sector_map, "TCS", limit=5, sector_bonus=0.0)
    assert [r["symbol"] for r in no_bonus] == ["HDFCBANK", "INFY"]


def test_get_similar_endpoint_and_redis_cache() -> None:
    rng = np.random.default_rng(7)
    # Recent trading dates within the last 365 days relative to IST now
    end_date = datetime.now(IST).date() - timedelta(days=1)
    dates = pd.bdate_range(end=end_date, periods=150, freq="B")
    r_base = rng.normal(0.0005, 0.012, size=150)
    r_infy = r_base * 0.9 + rng.normal(0.0, 0.004, size=150)
    r_rel = rng.normal(0.0, 0.012, size=150)

    def _bars(sym: str, rets: np.ndarray, start_price: float) -> pd.DataFrame:
        prices = start_price * np.cumprod(1.0 + rets)
        return pd.DataFrame(
            [
                {
                    "symbol": sym,
                    "timestamp": datetime(d.year, d.month, d.day, 10, 0, tzinfo=timezone.utc),
                    "open": float(p),
                    "high": float(p) * 1.01,
                    "low": float(p) * 0.99,
                    "close": float(p),
                    "volume": 100000,
                    "vwap": float(p),
                }
                for d, p in zip(dates, prices)
            ]
        )

    fake_store = _FakeStockStore(
        ohlcv_by_symbol={
            "TCS": _bars("TCS", r_base, 3800.0),
            "INFY": _bars("INFY", r_infy, 1600.0),
            "RELIANCE": _bars("RELIANCE", r_rel, 1300.0),
        },
        latest_closes=pd.DataFrame(
            [
                {"symbol": "INFY", "trade_date": end_date, "close": 1620.0, "prev_close": 1600.0},
                {"symbol": "RELIANCE", "trade_date": end_date, "close": 1290.0, "prev_close": 1300.0},
            ]
        ),
        latest_signals=pd.DataFrame(
            [
                {
                    "symbol": "INFY",
                    "trade_date": end_date,
                    "horizon_days": SIGNAL_HORIZON_DAYS,
                    "signal": "BUY",
                }
            ]
        ),
    )
    fake_redis = _FakeRedis()
    client = _make_client(fake_store, fake_redis=fake_redis)

    resp = client.get(f"{API_PREFIX}/stocks/tcs.ns/similar?limit=2")
    assert resp.status_code == 200
    body = resp.json()
    assert body["symbol"] == "TCS"
    assert body["count"] == 2
    assert body["similar"][0]["symbol"] == "INFY"
    assert body["similar"][0]["sector"] == "IT"
    assert body["similar"][0]["close"] == 1620.0
    assert body["similar"][0]["day_change_pct"] == 1.25
    assert body["similar"][0]["signal"] == "BUY"
    assert fake_redis.ttls.get("similar:TCS:2") == SIMILAR_CACHE_TTL_SECONDS

    # Second call hits Redis cache without calling store.get_ohlcv again
    calls_before = sum(1 for name, _ in fake_store.calls if name == "get_ohlcv")
    resp2 = client.get(f"{API_PREFIX}/stocks/TCS/similar?limit=2")
    assert resp2.status_code == 200
    assert resp2.json() == body
    calls_after = sum(1 for name, _ in fake_store.calls if name == "get_ohlcv")
    assert calls_after == calls_before

    # Unknown symbol -> 404
    assert client.get(f"{API_PREFIX}/stocks/XYZZ/similar").status_code == 404
