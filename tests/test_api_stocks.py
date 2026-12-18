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

import pandas as pd
from fastapi.testclient import TestClient

from config.settings import API_PREFIX, API_STALE_DAYS, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app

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
        key = str(symbols).upper()
        return self._ohlcv.get(key, pd.DataFrame())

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


def _make_client(fake_store: _FakeStockStore) -> TestClient:
    app = create_app()

    def _override() -> Generator[_FakeStockStore, None, None]:
        try:
            yield fake_store
        finally:
            fake_store.close()

    app.dependency_overrides[get_store] = _override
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

    # Symbol with no data (e.g. LTIM) appears with nulls, never fake values
    ltim = by_sym["LTIM"]
    assert ltim["sector"] == "IT"
    assert ltim["close"] is None
    assert ltim["day_change_pct"] is None
    assert ltim["signal"] is None
    assert ltim["confidence"] is None
    assert ltim["risk_rating"] is None
    assert ltim["as_of"] is None
    assert ltim["is_stale"] is None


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

    # Symbol with zero data (LTIM) returns valid empty profile
    ltim_resp = client.get(f"{API_PREFIX}/stocks/LTIM")
    assert ltim_resp.status_code == 200
    ltim_body = ltim_resp.json()
    assert ltim_body["symbol"] == "LTIM"
    assert ltim_body["sector"] == "IT"
    assert ltim_body["ohlcv"] == []
    assert ltim_body["fundamentals"] is None
    assert ltim_body["technicals"] is None
    assert ltim_body["analysis"] is None
    assert ltim_body["disclaimer"] == SEBI_DISCLAIMER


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

    # Empty symbol (LTIM) -> 200 with 0 bars
    empty_resp = client.get(f"{API_PREFIX}/stocks/LTIM/ohlcv")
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
