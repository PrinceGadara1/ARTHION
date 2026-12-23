"""
tests/test_api_screener.py

Unit tests for pure ``filter_stocks`` and API tests for ``GET /api/v1/screener``
covering enum ordering, Unknown risk exclusion, case-insensitive sector validation,
empty 200 results, confidence sorting, and 422 errors.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config import settings
from config.settings import (
    API_PREFIX,
    NIFTY_50_SECTORS,
    NIFTY_50_TICKERS,
    SEBI_DISCLAIMER,
    SIGNAL_HORIZON_DAYS,
)
from src.api.deps import get_store
from src.api.main import create_app
from src.api.schemas import RiskLevel, SignalLevel, StockListItem
from src.api.services.screener_service import (
    UNIVERSE_CACHE_KEY,
    UNIVERSE_CACHE_TTL_SECONDS,
    filter_stocks,
    sentiment_trend,
)
from src.auth.tokens import create_access_token

IST = ZoneInfo("Asia/Kolkata")
_TEST_SECRET = "c" * 48


def _sample_items() -> list[StockListItem]:
    return [
        StockListItem(symbol="TCS", sector="IT", signal="BUY", confidence=0.82, risk_rating="Low"),
        StockListItem(symbol="INFY", sector="IT", signal="HOLD", confidence=0.65, risk_rating="Medium"),
        StockListItem(symbol="WIPRO", sector="IT", signal="BUY", confidence=0.90, risk_rating="High"),
        StockListItem(symbol="TECHM", sector="IT", signal="SELL", confidence=0.70, risk_rating="Low"),
        StockListItem(symbol="TMPV", sector="Automobile", signal="BUY", confidence=0.75, risk_rating="Unknown"),
        StockListItem(symbol="RELIANCE", sector="Energy", signal="BUY", confidence=0.60, risk_rating="Medium"),
        StockListItem(symbol="LTIM", sector="IT", signal=None, confidence=None, risk_rating=None),
    ]


def test_filter_stocks_pure_individual_and_combined() -> None:
    items = _sample_items()

    # min_signal=HOLD keeps HOLD and BUY, sorted by confidence desc
    sig_filtered = filter_stocks(items, min_signal=SignalLevel.HOLD)
    assert [s.symbol for s in sig_filtered] == ["WIPRO", "TCS", "TMPV", "INFY", "RELIANCE"]

    # max_risk=Medium keeps Low and Medium and excludes High, Unknown, and None
    risk_filtered = filter_stocks(items, max_risk=RiskLevel.MEDIUM)
    assert [s.symbol for s in risk_filtered] == ["TCS", "TECHM", "INFY", "RELIANCE"]
    assert all(s.risk_rating in ("Low", "Medium") for s in risk_filtered)

    # Without max_risk, Unknown is NOT excluded
    no_risk_cap = filter_stocks(items, sector="Automobile")
    assert [s.symbol for s in no_risk_cap] == ["TMPV"]

    # sector case-insensitive
    it_only = filter_stocks(items, sector="it")
    assert [s.symbol for s in it_only] == ["WIPRO", "TCS", "TECHM", "INFY", "LTIM"]

    # min_confidence
    high_conf = filter_stocks(items, min_confidence=0.75)
    assert [s.symbol for s in high_conf] == ["WIPRO", "TCS", "TMPV"]

    # limit
    top_2 = filter_stocks(items, limit=2)
    assert [s.symbol for s in top_2] == ["WIPRO", "TCS"]

    # combined filters
    combined = filter_stocks(
        items,
        min_signal=SignalLevel.HOLD,
        max_risk=RiskLevel.MEDIUM,
        sector="IT",
        min_confidence=0.65,
    )
    assert [s.symbol for s in combined] == ["TCS", "INFY"]

    # combined strict BUY + Medium + IT
    strict_buy = filter_stocks(
        items,
        min_signal=SignalLevel.BUY,
        max_risk=RiskLevel.MEDIUM,
        sector="IT",
    )
    assert [s.symbol for s in strict_buy] == ["TCS"]


class _FakeScreenerStore:
    def __init__(
        self,
        closes_df: pd.DataFrame,
        signals_df: pd.DataFrame,
        fundamentals_df: pd.DataFrame | None = None,
        sentiment_df: pd.DataFrame | None = None,
    ) -> None:
        self.calls: list[str] = []
        self._closes = closes_df
        self._signals = signals_df
        self._fundamentals = (
            fundamentals_df
            if fundamentals_df is not None
            else pd.DataFrame(
                columns=[
                    "symbol",
                    "pe_ratio",
                    "pb_ratio",
                    "market_cap",
                    "roe",
                    "debt_equity",
                    "revenue_growth",
                    "updated_at",
                ]
            )
        )
        self._sentiment = (
            sentiment_df
            if sentiment_df is not None
            else pd.DataFrame(
                columns=[
                    "symbol",
                    "trade_date",
                    "finbert_score",
                    "vader_score",
                    "n_articles",
                    "computed_at",
                ]
            )
        )
        self._users = {
            1: {"id": 1, "email": "free@example.com", "tier": "free", "is_active": True},
            2: {"id": 2, "email": "prem@example.com", "tier": "premium", "is_active": True},
        }

    def get_user_by_id(self, user_id: int) -> dict | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        self.calls.append("get_latest_closes")
        return self._closes

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append("get_latest_signals")
        return self._signals

    def get_fundamentals(self, symbol: str | None = None) -> pd.DataFrame:
        self.calls.append("get_fundamentals")
        if symbol is None:
            return self._fundamentals
        return self._fundamentals[self._fundamentals["symbol"] == symbol]

    def get_daily_sentiment(
        self,
        symbol: str | None = None,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        self.calls.append("get_daily_sentiment")
        df = self._sentiment
        if symbol is not None and not df.empty:
            df = df[df["symbol"] == symbol]
        return df

    def close(self) -> None:
        pass


def _make_client(
    *,
    fundamentals_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
    fake_redis: fakeredis.FakeRedis | None = None,
) -> tuple[TestClient, _FakeScreenerStore, fakeredis.FakeRedis]:
    today_ist = datetime.now(IST).date()
    closes_df = pd.DataFrame(
        [
            {"symbol": "TCS", "trade_date": today_ist, "close": Decimal("4000"), "prev_close": Decimal("3950")},
            {"symbol": "INFY", "trade_date": today_ist, "close": 1900.0, "prev_close": 1880.0},
            {"symbol": "HCLTECH", "trade_date": today_ist, "close": 1800.0, "prev_close": 1780.0},
            {"symbol": "TMPV", "trade_date": today_ist, "close": 800.0, "prev_close": 790.0},
        ]
    )
    signals_df = pd.DataFrame(
        [
            {"symbol": "TCS", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.82"), "risk_rating": "Medium"},
            {"symbol": "INFY", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.91"), "risk_rating": "Low"},
            {"symbol": "HCLTECH", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.95"), "risk_rating": "High"},
            {"symbol": "TMPV", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.88"), "risk_rating": "Unknown"},
        ]
    )

    fake_store = _FakeScreenerStore(
        closes_df,
        signals_df,
        fundamentals_df=fundamentals_df,
        sentiment_df=sentiment_df,
    )
    redis_client = fake_redis if fake_redis is not None else fakeredis.FakeRedis(decode_responses=True)
    app = create_app(redis_client_factory=lambda: redis_client)

    def _override() -> Generator[_FakeScreenerStore, None, None]:
        yield fake_store

    app.dependency_overrides[get_store] = _override
    return TestClient(app), fake_store, redis_client


def test_screener_endpoint_combined_and_empty_params() -> None:
    client, fake_store, _ = _make_client()

    resp = client.get(
        f"{API_PREFIX}/screener?min_signal=BUY&max_risk=medium&sector=it&min_confidence=&limit="
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["filters"] == {
        "min_signal": "BUY",
        "max_risk": "Medium",
        "sector": "IT",
        "min_confidence": None,
        "limit": None,
    }
    assert body["count"] == 2
    assert [s["symbol"] for s in body["stocks"]] == ["INFY", "TCS"]  # sorted confidence desc (0.91 > 0.82)
    assert body["disclaimer"] == SEBI_DISCLAIMER
    assert len(fake_store.calls) == 2


def test_screener_empty_match_returns_200_empty_list() -> None:
    client, _, _ = _make_client()

    resp = client.get(f"{API_PREFIX}/screener?min_signal=BUY&sector=Telecom")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 0
    assert body["stocks"] == []
    assert body["disclaimer"] == SEBI_DISCLAIMER


def test_screener_invalid_enum_and_invalid_sector_return_422() -> None:
    client, _, _ = _make_client()

    bad_sig = client.get(f"{API_PREFIX}/screener?min_signal=STRONGBUY")
    assert bad_sig.status_code == 422
    assert bad_sig.json()["code"] == 422

    bad_risk = client.get(f"{API_PREFIX}/screener?max_risk=Unknown")
    assert bad_risk.status_code == 422
    assert bad_risk.json()["code"] == 422

    bad_sector = client.get(f"{API_PREFIX}/screener?sector=Crypto")
    assert bad_sector.status_code == 422
    err_msg = bad_sector.json()["error"]
    for valid_sector in sorted(set(NIFTY_50_SECTORS.values())):
        assert valid_sector in err_msg


def test_screener_min_confidence_requires_premium(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    client, _, _ = _make_client()

    # Anonymous with min_confidence -> 403
    anon = client.get(f"{API_PREFIX}/screener?min_confidence=0.85")
    assert anon.status_code == 403
    assert anon.json() == {
        "error": "Premium subscription required for min_confidence",
        "code": 403,
    }

    # Free user with min_confidence -> 403
    free_tok, _, _ = create_access_token(1, "free")
    free_resp = client.get(
        f"{API_PREFIX}/screener?min_confidence=0.85",
        headers={"Authorization": f"Bearer {free_tok}"},
    )
    assert free_resp.status_code == 403
    assert free_resp.json() == {
        "error": "Premium subscription required for min_confidence",
        "code": 403,
    }

    # Premium user with min_confidence -> 200 filtered
    prem_tok, _, _ = create_access_token(2, "premium")
    prem_resp = client.get(
        f"{API_PREFIX}/screener?min_confidence=0.90",
        headers={"Authorization": f"Bearer {prem_tok}"},
    )
    assert prem_resp.status_code == 200
    assert [s["symbol"] for s in prem_resp.json()["stocks"]] == ["HCLTECH", "INFY"]


def test_screener_openapi_documents_unknown_risk_exclusion() -> None:
    client, _, _ = _make_client()
    schema = client.get("/openapi.json").json()
    op = schema["paths"][f"{API_PREFIX}/screener"]["get"]
    combined_doc = op.get("description", "") + " ".join(
        p.get("description", "") for p in op.get("parameters", [])
    )
    assert "Unknown" in combined_doc
    assert "premium" in combined_doc.lower()


def test_sentiment_trend_pure() -> None:
    today = date(2026, 12, 20)

    # Empty or None
    assert sentiment_trend(None, today) == (None, None, None)
    assert sentiment_trend(pd.DataFrame(), today) == (None, None, None)

    # Only current window -> score + article count populated, trend stays None
    curr_only = pd.DataFrame(
        [
            {"trade_date": today - timedelta(days=1), "finbert_score": 0.4, "n_articles": 3},
        ]
    )
    assert sentiment_trend(curr_only, today) == (0.4, None, 3)

    # Only previous window -> all None
    prev_only = pd.DataFrame(
        [
            {"trade_date": today - timedelta(days=8), "finbert_score": 0.2, "n_articles": 2},
        ]
    )
    assert sentiment_trend(prev_only, today) == (None, None, None)

    # Exact +0.05 threshold (0.15 - 0.10 == 0.04999999999999999 in IEEE 754) -> improving
    exact_up = pd.DataFrame(
        [
            {"trade_date": today - timedelta(days=1), "finbert_score": 0.15, "n_articles": 2},
            {"trade_date": today - timedelta(days=8), "finbert_score": 0.10, "n_articles": 2},
        ]
    )
    assert sentiment_trend(exact_up, today) == (0.15, "improving", 2)

    # Exact -0.05 threshold -> deteriorating
    exact_down = pd.DataFrame(
        [
            {"trade_date": today - timedelta(days=1), "finbert_score": 0.10, "n_articles": 2},
            {"trade_date": today - timedelta(days=8), "finbert_score": 0.15, "n_articles": 2},
        ]
    )
    assert sentiment_trend(exact_down, today) == (0.1, "deteriorating", 2)

    # Inside dead band -> flat
    flat_df = pd.DataFrame(
        [
            {"trade_date": today - timedelta(days=1), "finbert_score": 0.149, "n_articles": 2},
            {"trade_date": today - timedelta(days=8), "finbert_score": 0.10, "n_articles": 2},
        ]
    )
    assert sentiment_trend(flat_df, today) == (0.149, "flat", 2)

    # Weighted mean (not unweighted):
    # curr: (0.8 * 9 + 0.0 * 1) / 10 = 0.72 (unweighted would be 0.40)
    # prev: (0.6 * 1 + 0.0 * 3) / 4 = 0.15
    # rows older than 13 days ignored
    weighted_df = pd.DataFrame(
        [
            {"trade_date": today, "finbert_score": 0.8, "n_articles": 9},
            {"trade_date": today - timedelta(days=6), "finbert_score": 0.0, "n_articles": 1},
            {"trade_date": today - timedelta(days=7), "finbert_score": 0.6, "n_articles": 1},
            {"trade_date": today - timedelta(days=13), "finbert_score": 0.0, "n_articles": 3},
            {"trade_date": today - timedelta(days=14), "finbert_score": -1.0, "n_articles": 100},
        ]
    )
    assert sentiment_trend(weighted_df, today) == (0.72, "improving", 10)


def test_screener_universe_shape_nulls_and_missing_fundamentals() -> None:
    today_ist = datetime.now(IST).date()
    fundamentals_df = pd.DataFrame(
        [
            {"symbol": "TCS", "pe_ratio": Decimal("28.4"), "market_cap": Decimal("14500000000000")},
            # INFY intentionally omitted -> no fundamentals row
            {"symbol": "HCLTECH", "pe_ratio": None, "market_cap": Decimal("2800000000000")},
        ]
    )
    sentiment_df = pd.DataFrame(
        [
            {"symbol": "TCS", "trade_date": today_ist - timedelta(days=1), "finbert_score": 0.5, "n_articles": 4},
            {"symbol": "TCS", "trade_date": today_ist - timedelta(days=8), "finbert_score": 0.2, "n_articles": 2},
        ]
    )
    client, fake_store, fake_redis = _make_client(
        fundamentals_df=fundamentals_df,
        sentiment_df=sentiment_df,
    )

    resp = client.get(f"{API_PREFIX}/screener/universe")
    assert resp.status_code == 200
    body = resp.json()

    assert set(body.keys()) == {"as_of", "count", "stocks", "disclaimer"}
    assert body["as_of"] == today_ist.isoformat()
    assert body["count"] == len(NIFTY_50_TICKERS)
    assert body["disclaimer"] == SEBI_DISCLAIMER

    by_sym = {row["symbol"]: row for row in body["stocks"]}
    assert set(by_sym["TCS"].keys()) == {
        "symbol",
        "sector",
        "close",
        "day_change_pct",
        "market_cap",
        "pe_ratio",
        "signal",
        "confidence",
        "risk_rating",
        "sentiment_score_7d",
        "sentiment_trend",
        "n_articles_7d",
    }

    # TCS enriched with fundamentals + sentiment
    assert by_sym["TCS"]["pe_ratio"] == pytest.approx(28.4)
    assert by_sym["TCS"]["market_cap"] == pytest.approx(14.5e12)
    assert by_sym["TCS"]["sentiment_score_7d"] == pytest.approx(0.5)
    assert by_sym["TCS"]["sentiment_trend"] == "improving"
    assert by_sym["TCS"]["n_articles_7d"] == 4

    # INFY has no fundamentals -> None (never 0)
    assert by_sym["INFY"]["market_cap"] is None
    assert by_sym["INFY"]["pe_ratio"] is None
    assert by_sym["INFY"]["close"] == pytest.approx(1900.0)
    assert by_sym["INFY"]["sentiment_score_7d"] is None
    assert by_sym["INFY"]["sentiment_trend"] is None
    assert by_sym["INFY"]["n_articles_7d"] is None

    # Symbol with no DB rows at all keeps every optional field None
    assert by_sym["JIOFIN"]["close"] is None
    assert by_sym["JIOFIN"]["day_change_pct"] is None
    assert by_sym["JIOFIN"]["market_cap"] is None
    assert by_sym["JIOFIN"]["pe_ratio"] is None
    assert by_sym["JIOFIN"]["sentiment_score_7d"] is None
    assert by_sym["JIOFIN"]["sentiment_trend"] is None
    assert by_sym["JIOFIN"]["n_articles_7d"] is None

    # Cached in Redis with 120s TTL
    ttl = fake_redis.ttl(UNIVERSE_CACHE_KEY)
    assert 0 < ttl <= UNIVERSE_CACHE_TTL_SECONDS
    assert len(fake_store.calls) == 4

    # Second request hits Redis cache without querying the store
    resp2 = client.get(f"{API_PREFIX}/screener/universe")
    assert resp2.status_code == 200
    assert resp2.json() == body
    assert len(fake_store.calls) == 4


def test_screener_universe_empty_sentiment_yields_null_trends() -> None:
    client, _, _ = _make_client(sentiment_df=pd.DataFrame())
    resp = client.get(f"{API_PREFIX}/screener/universe")
    assert resp.status_code == 200
    stocks = resp.json()["stocks"]
    assert len(stocks) == len(NIFTY_50_TICKERS)
    assert all(row["sentiment_trend"] is None for row in stocks)
    assert all(row["sentiment_score_7d"] is None for row in stocks)
    assert all(row["n_articles_7d"] is None for row in stocks)


def test_screener_universe_openapi_metadata() -> None:
    client, _, _ = _make_client()
    schema = client.get("/openapi.json").json()
    op = schema["paths"][f"{API_PREFIX}/screener/universe"]["get"]
    assert "screener" in op.get("tags", [])
    for code in ("401", "404", "422", "429"):
        assert code in op.get("responses", {})
    resp_schema = schema["components"]["schemas"]["ScreenerUniverseResponse"]
    assert "example" in resp_schema
