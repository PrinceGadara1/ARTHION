"""
tests/test_api_screener.py

Unit tests for pure ``filter_stocks`` and API tests for ``GET /api/v1/screener``
covering enum ordering, Unknown risk exclusion, case-insensitive sector validation,
empty 200 results, confidence sorting, and 422 errors.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX, NIFTY_50_SECTORS, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app
from src.api.schemas import RiskLevel, SignalLevel, StockListItem
from src.api.services.screener_service import filter_stocks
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
    def __init__(self, closes_df: pd.DataFrame, signals_df: pd.DataFrame) -> None:
        self.calls: list[str] = []
        self._closes = closes_df
        self._signals = signals_df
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

    def close(self) -> None:
        pass


def _make_client() -> tuple[TestClient, _FakeScreenerStore]:
    today_ist = datetime.now(IST).date()
    closes_df = pd.DataFrame(
        [
            {"symbol": "TCS", "trade_date": today_ist, "close": Decimal("4000"), "prev_close": Decimal("3950")},
            {"symbol": "INFY", "trade_date": today_ist, "close": 1900.0, "prev_close": 1880.0},
            {"symbol": "WIPRO", "trade_date": today_ist, "close": 300.0, "prev_close": 295.0},
            {"symbol": "TMPV", "trade_date": today_ist, "close": 800.0, "prev_close": 790.0},
        ]
    )
    signals_df = pd.DataFrame(
        [
            {"symbol": "TCS", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.82"), "risk_rating": "Medium"},
            {"symbol": "INFY", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.91"), "risk_rating": "Low"},
            {"symbol": "WIPRO", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.95"), "risk_rating": "High"},
            {"symbol": "TMPV", "trade_date": today_ist, "horizon_days": SIGNAL_HORIZON_DAYS, "signal": "BUY", "confidence": Decimal("0.88"), "risk_rating": "Unknown"},
        ]
    )

    fake_store = _FakeScreenerStore(closes_df, signals_df)
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(redis_client_factory=lambda: fake_redis)

    def _override() -> Generator[_FakeScreenerStore, None, None]:
        yield fake_store

    app.dependency_overrides[get_store] = _override
    return TestClient(app), fake_store


def test_screener_endpoint_combined_and_empty_params() -> None:
    client, fake_store = _make_client()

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
    client, _ = _make_client()

    resp = client.get(f"{API_PREFIX}/screener?min_signal=BUY&sector=Telecom")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 0
    assert body["stocks"] == []
    assert body["disclaimer"] == SEBI_DISCLAIMER


def test_screener_invalid_enum_and_invalid_sector_return_422() -> None:
    client, _ = _make_client()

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
    client, _ = _make_client()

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
    assert [s["symbol"] for s in prem_resp.json()["stocks"]] == ["WIPRO", "INFY"]


def test_screener_openapi_documents_unknown_risk_exclusion() -> None:
    client, _ = _make_client()
    schema = client.get("/openapi.json").json()
    op = schema["paths"][f"{API_PREFIX}/screener"]["get"]
    combined_doc = op.get("description", "") + " ".join(
        p.get("description", "") for p in op.get("parameters", [])
    )
    assert "Unknown" in combined_doc
    assert "premium" in combined_doc.lower()
