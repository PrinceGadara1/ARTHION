"""
tests/test_api_market.py

API and unit tests for GET /api/v1/market/overview, MarketService, and
DataStore.get_latest_market_caps() using fakes only (no live DB, Redis, or network).
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from config.settings import (
    API_PREFIX,
    API_STALE_DAYS,
    INDEX_DAILY_CACHE_TTL,
    MARKET_OVERVIEW_CACHE_TTL,
    SEBI_DISCLAIMER,
)
from src.api.deps import get_redis_client, get_store
from src.api.main import create_app
from src.api.routers.market import get_index_source
from src.api.schemas import MarketIndexQuote, MarketOverviewResponse
from src.api.services.market_service import OVERVIEW_CACHE_KEY
from src.database.data_store import DataStore

IST = ZoneInfo("Asia/Kolkata")


class _FakeMarketStore:
    def __init__(
        self,
        *,
        latest_closes: pd.DataFrame | None = None,
        latest_signals: pd.DataFrame | None = None,
        market_caps: dict[str, float] | None = None,
    ) -> None:
        self._latest_closes = latest_closes if latest_closes is not None else pd.DataFrame()
        self._latest_signals = latest_signals if latest_signals is not None else pd.DataFrame()
        self._market_caps = dict(market_caps) if market_caps is not None else {}
        self.calls: list[str] = []
        self.closed = False

    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        self.calls.append("get_latest_closes")
        return self._latest_closes

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append("get_latest_signals")
        return self._latest_signals

    def get_latest_market_caps(self) -> dict[str, float]:
        self.calls.append("get_latest_market_caps")
        return dict(self._market_caps)

    def close(self) -> None:
        self.closed = True


class _FakeRedis:
    def __init__(self, *, fail: bool = False) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}
        self.gets: list[str] = []
        self.sets: list[tuple[str, int | None]] = []
        self.fail = fail

    def get(self, key: str) -> str | None:
        self.gets.append(key)
        if self.fail:
            raise ConnectionError("redis down")
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.sets.append((key, ex))
        if self.fail:
            raise ConnectionError("redis down")
        self.store[key] = value
        self.ttls[key] = ex
        return True

    def expire(self, key: str, ttl: int) -> bool:
        self.ttls[key] = ttl
        return True

    def delete(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0


class _FakeIndexSource:
    def __init__(self, quotes: dict[str, MarketIndexQuote] | None = None) -> None:
        self._quotes = quotes or {}
        self.calls: list[tuple[str, str, str]] = []

    def get_daily_quote(self, symbol: str, yf_ticker: str, name: str) -> MarketIndexQuote | None:
        self.calls.append((symbol, yf_ticker, name))
        return self._quotes.get(symbol)


class _RaisingIndexSource:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def get_daily_quote(self, symbol: str, yf_ticker: str, name: str) -> MarketIndexQuote | None:
        self.calls.append((symbol, yf_ticker, name))
        raise RuntimeError("yfinance exploded")


def _sample_quotes() -> dict[str, MarketIndexQuote]:
    return {
        "NIFTY50": MarketIndexQuote(
            symbol="NIFTY50",
            name="NIFTY 50",
            price=24500.0,
            prev_close=24400.0,
            change=100.0,
            change_pct=(100.0 / 24400.0) * 100.0,
            ts="2026-12-18T00:00:00+05:30",
            source="daily",
        ),
        "SENSEX": MarketIndexQuote(
            symbol="SENSEX",
            name="SENSEX",
            price=80200.0,
            prev_close=80400.0,
            change=-200.0,
            change_pct=(-200.0 / 80400.0) * 100.0,
            ts="2026-12-18T00:00:00+05:30",
            source="daily",
        ),
    }


def _make_client(
    store: _FakeMarketStore,
    redis_client: _FakeRedis | None = None,
    index_source: Any | None = None,
) -> TestClient:
    fake_redis = redis_client if redis_client is not None else _FakeRedis()
    fake_idx = index_source if index_source is not None else _FakeIndexSource(_sample_quotes())

    app = create_app(redis_client_factory=lambda: fake_redis)

    def _override_store() -> Generator[_FakeMarketStore, None, None]:
        try:
            yield store
        finally:
            store.close()

    app.dependency_overrides[get_store] = _override_store
    app.dependency_overrides[get_redis_client] = lambda: fake_redis
    app.dependency_overrides[get_index_source] = lambda: fake_idx
    return TestClient(app)


def _row(symbol: str, trade_date: date, close: float, prev_close: float | None) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "trade_date": trade_date,
        "close": close,
        "prev_close": prev_close,
    }


def test_market_overview_top5_ordering_ties_breadth_and_schema() -> None:
    today = datetime.now(IST).date()
    # 12 stocks with valid day_change_pct (including ties on both ends and one 0% unchanged)
    closes = pd.DataFrame(
        [
            # Gainers (two tied at +5.0%, ordered alphabetically: HCLTECH before TCS)
            _row("TCS", today, 105.0, 100.0),         # +5.0%
            _row("HCLTECH", today, 105.0, 100.0),     # +5.0%
            _row("INFY", today, 104.0, 100.0),        # +4.0%
            _row("BEL", today, 103.0, 100.0),         # +3.0%
            _row("TECHM", today, 102.0, 100.0),       # +2.0%
            _row("RELIANCE", today, 101.0, 100.0),    # +1.0% (6th gainer, excluded from top 5)
            # Unchanged
            _row("ONGC", today, 100.0, 100.0),        # 0.0%
            # Losers (two tied at -4.0%, ordered alphabetically: ICICIBANK before SBIN)
            _row("SBIN", today, 96.0, 100.0),         # -4.0%
            _row("ICICIBANK", today, 96.0, 100.0),    # -4.0%
            _row("HDFCBANK", today, 97.0, 100.0),     # -3.0%
            _row("AXISBANK", today, 98.0, 100.0),     # -2.0%
            _row("KOTAKBANK", today, 99.0, 100.0),    # -1.0%
        ]
    )
    store = _FakeMarketStore(latest_closes=closes)
    client = _make_client(store)

    resp = client.get(f"{API_PREFIX}/market/overview")
    assert resp.status_code == 200
    body = resp.json()

    # Validate full response matches Pydantic schema
    parsed = MarketOverviewResponse.model_validate(body)
    assert parsed.as_of == today
    assert parsed.is_stale is False
    assert parsed.disclaimer == SEBI_DISCLAIMER

    # Breadth: 6 advancers, 5 decliners, 1 unchanged
    assert body["breadth"] == {"advancers": 6, "decliners": 5, "unchanged": 1}

    # Top 5 gainers ordered desc by day_change_pct, ties broken asc by symbol
    assert [(g["symbol"], g["day_change_pct"]) for g in body["gainers"]] == [
        ("HCLTECH", 5.0),
        ("TCS", 5.0),
        ("INFY", 4.0),
        ("BEL", 3.0),
        ("TECHM", 2.0),
    ]

    # Top 5 losers ordered asc by day_change_pct, ties broken asc by symbol
    assert [(lo["symbol"], lo["day_change_pct"]) for lo in body["losers"]] == [
        ("ICICIBANK", -4.0),
        ("SBIN", -4.0),
        ("HDFCBANK", -3.0),
        ("AXISBANK", -2.0),
        ("KOTAKBANK", -1.0),
    ]

    # Indices present with source = "daily"
    assert [idx["symbol"] for idx in body["indices"]] == ["NIFTY50", "SENSEX"]
    assert all(idx["source"] == "daily" for idx in body["indices"])


def test_market_overview_null_day_change_excluded_from_all_calculations() -> None:
    today = datetime.now(IST).date()
    stale_date = today - timedelta(days=API_STALE_DAYS + 5)

    closes = pd.DataFrame(
        [
            _row("TCS", today, 110.0, 100.0),          # IT: +10%
            _row("INFY", today, 90.0, 100.0),          # IT: -10%
            # Null day_change_pct (prev_close=None) and stale date: must be excluded everywhere
            _row("HCLTECH", stale_date, 500.0, None),
            # Null prev_close as NaN
            _row("RELIANCE", today, 1200.0, float("nan")),
            # Zero prev_close yields day_change_pct=None
            _row("ONGC", today, 200.0, 0.0),
        ]
    )
    # Both counted IT stocks have market_cap; excluded HCLTECH does NOT.
    # Sector IT must still use market_cap weighting!
    market_caps = {
        "TCS": 300.0,
        "INFY": 100.0,
    }
    store = _FakeMarketStore(latest_closes=closes, market_caps=market_caps)
    client = _make_client(store)

    resp = client.get(f"{API_PREFIX}/market/overview")
    assert resp.status_code == 200
    body = resp.json()

    assert body["as_of"] == today.isoformat()
    assert body["is_stale"] is False
    # Excluded rows never count as unchanged (0%) or in sector count
    assert body["breadth"] == {"advancers": 1, "decliners": 1, "unchanged": 0}
    assert len(body["gainers"]) == 2
    assert len(body["losers"]) == 2
    assert "HCLTECH" not in {g["symbol"] for g in body["gainers"]}
    assert "RELIANCE" not in {g["symbol"] for g in body["gainers"]}
    assert "ONGC" not in {g["symbol"] for g in body["gainers"]}

    assert len(body["sectors"]) == 1
    it = body["sectors"][0]
    assert it["sector"] == "IT"
    assert it["count"] == 2
    assert it["advancers"] == 1
    assert it["decliners"] == 1
    assert it["weighting"] == "market_cap"
    # (10% * 300 + (-10%) * 100) / 400 = +5.0%
    assert it["change_pct"] == pytest.approx(5.0)


def test_market_overview_sector_weighting_cap_and_equal() -> None:
    today = datetime.now(IST).date()
    closes = pd.DataFrame(
        [
            # IT sector: ALL counted stocks have market_cap -> market_cap weighted
            _row("TCS", today, 104.0, 100.0),         # +4%
            _row("INFY", today, 101.0, 100.0),        # +1%
            # Energy sector: ONGC missing market_cap -> equal weighted
            _row("RELIANCE", today, 106.0, 100.0),    # +6%
            _row("ONGC", today, 98.0, 100.0),         # -2%
        ]
    )
    market_caps = {
        "TCS": 900.0,
        "INFY": 100.0,
        "RELIANCE": 1000.0,
        # ONGC intentionally missing
    }
    store = _FakeMarketStore(latest_closes=closes, market_caps=market_caps)
    client = _make_client(store)

    resp = client.get(f"{API_PREFIX}/market/overview")
    assert resp.status_code == 200
    sectors_by_name = {s["sector"]: s for s in resp.json()["sectors"]}

    it = sectors_by_name["IT"]
    assert it["weighting"] == "market_cap"
    # (4 * 900 + 1 * 100) / 1000 = 3.7%
    assert it["change_pct"] == pytest.approx(3.7)
    assert it["count"] == 2
    assert it["advancers"] == 2
    assert it["decliners"] == 0

    energy = sectors_by_name["Energy"]
    assert energy["weighting"] == "equal"
    # (6 + (-2)) / 2 = 2.0%
    assert energy["change_pct"] == pytest.approx(2.0)
    assert energy["count"] == 2
    assert energy["advancers"] == 1
    assert energy["decliners"] == 1


def test_market_overview_index_source_raising_returns_200_empty_indices() -> None:
    today = datetime.now(IST).date()
    closes = pd.DataFrame([_row("RELIANCE", today, 102.0, 100.0)])
    store = _FakeMarketStore(latest_closes=closes)
    redis = _FakeRedis()
    raising_source = _RaisingIndexSource()
    client = _make_client(store, redis_client=redis, index_source=raising_source)

    resp = client.get(f"{API_PREFIX}/market/overview")
    assert resp.status_code == 200
    body = resp.json()
    MarketOverviewResponse.model_validate(body)
    assert body["indices"] == []
    assert len(raising_source.calls) == 2
    # Failed index fetches must NOT be cached under index_daily:*
    assert "index_daily:NIFTY50" not in redis.store
    assert "index_daily:SENSEX" not in redis.store


def test_market_overview_redis_caching_ttls_and_degradation() -> None:
    today = datetime.now(IST).date()
    closes = pd.DataFrame([_row("RELIANCE", today, 102.0, 100.0)])
    store = _FakeMarketStore(latest_closes=closes)
    redis = _FakeRedis()
    idx_source = _FakeIndexSource(_sample_quotes())
    client = _make_client(store, redis_client=redis, index_source=idx_source)

    # First call populates index caches (300s) and overview cache (30s)
    resp1 = client.get(f"{API_PREFIX}/market/overview")
    assert resp1.status_code == 200
    assert store.calls.count("get_latest_closes") == 1
    assert len(idx_source.calls) == 2
    assert redis.ttls[OVERVIEW_CACHE_KEY] == MARKET_OVERVIEW_CACHE_TTL == 30
    assert redis.ttls["index_daily:NIFTY50"] == INDEX_DAILY_CACHE_TTL == 300
    assert redis.ttls["index_daily:SENSEX"] == INDEX_DAILY_CACHE_TTL == 300

    # Second call hits overview cache: no DB or index source calls
    resp2 = client.get(f"{API_PREFIX}/market/overview")
    assert resp2.status_code == 200
    assert resp2.json() == resp1.json()
    assert store.calls.count("get_latest_closes") == 1
    assert len(idx_source.calls) == 2

    # Drop overview cache only: DB is queried again, index quotes come from 300s cache
    redis.delete(OVERVIEW_CACHE_KEY)
    resp3 = client.get(f"{API_PREFIX}/market/overview")
    assert resp3.status_code == 200
    assert store.calls.count("get_latest_closes") == 2
    assert len(idx_source.calls) == 2

    # Redis down: endpoint still returns HTTP 200 gracefully
    failing_client = _make_client(
        _FakeMarketStore(latest_closes=closes),
        redis_client=_FakeRedis(fail=True),
        index_source=_FakeIndexSource(_sample_quotes()),
    )
    resp_down = failing_client.get(f"{API_PREFIX}/market/overview")
    assert resp_down.status_code == 200
    MarketOverviewResponse.model_validate(resp_down.json())


def test_market_overview_openapi_tag_and_public_access() -> None:
    app = create_app(redis_client_factory=lambda: _FakeRedis())
    schema = app.openapi()
    tag_names = {tag["name"] for tag in schema.get("tags", [])}
    assert "market" in tag_names
    path_item = schema["paths"][f"{API_PREFIX}/market/overview"]["get"]
    assert "market" in path_item["tags"]
    assert "429" in path_item["responses"]


def test_datastore_get_latest_market_caps() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE fundamentals (
                    symbol TEXT PRIMARY KEY,
                    pe_ratio REAL,
                    pb_ratio REAL,
                    market_cap REAL,
                    roe REAL,
                    debt_equity REAL,
                    updated_at TEXT
                )
                """
            )
        )
        rows = [
            ("reliance", 1800000000000.0),
            ("TCS", Decimal("1400000000000.5")),
            ("INFY", None),
            ("WIPRO", 0.0),
            ("SBIN", -100.0),
        ]
        for sym, cap in rows:
            val = float(cap) if cap is not None else None
            conn.execute(
                text("INSERT INTO fundamentals (symbol, market_cap) VALUES (:s, :c)"),
                {"s": sym, "c": val},
            )

    store = DataStore(engine=engine)
    try:
        caps = store.get_latest_market_caps()
        assert caps == {
            "RELIANCE": 1800000000000.0,
            "TCS": 1400000000000.5,
        }
    finally:
        store.close()
