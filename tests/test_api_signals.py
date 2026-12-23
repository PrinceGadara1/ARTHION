"""
tests/test_api_signals.py

API tests for GET /stocks/{symbol}/signal, GET /stocks/{symbol}/news,
and GET /nifty/prediction using FastAPI dependency_overrides with fake stores.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX, API_STALE_DAYS, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app
from src.auth.tokens import create_access_token

IST = ZoneInfo("Asia/Kolkata")
_TEST_SECRET = "g" * 48


class _FakeSignalsStore:
    def __init__(
        self,
        *,
        signals_by_symbol: dict[str, pd.DataFrame] | None = None,
        news_by_symbol: dict[str, list[dict]] | None = None,
        nifty_df: pd.DataFrame | None = None,
        users: dict[int, dict] | None = None,
    ) -> None:
        self._signals = signals_by_symbol or {}
        self._news = news_by_symbol or {}
        self._nifty = nifty_df if nifty_df is not None else pd.DataFrame()
        self._users = users or {
            1: {"id": 1, "email": "u@example.com", "tier": "free", "is_active": True}
        }
        self.closed = False

    def get_user_by_id(self, user_id: int) -> dict | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        key = str(symbol).upper() if symbol else ""
        return self._signals.get(key, pd.DataFrame())

    def get_news_by_ticker(
        self,
        ticker: str,
        limit: int = 50,
        since: datetime | None = None,
    ) -> list[dict]:
        return list(self._news.get(ticker.upper(), []))[:limit]

    def get_latest_nifty_prediction(self, trade_date=None) -> pd.DataFrame:
        return self._nifty

    def close(self) -> None:
        self.closed = True


def _make_client(fake_store: _FakeSignalsStore) -> TestClient:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(redis_client_factory=lambda: fake_redis)

    def _override() -> Generator[_FakeSignalsStore, None, None]:
        try:
            yield fake_store
        finally:
            fake_store.close()

    app.dependency_overrides[get_store] = _override
    return TestClient(app)


def _auth_header(monkeypatch: pytest.MonkeyPatch, user_id: int = 1, tier: str = "free") -> dict[str, str]:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    token, _, _ = create_access_token(user_id, tier)
    return {"Authorization": f"Bearer {token}"}


def test_stock_signal_happy_path_and_stale_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    today_ist = datetime.now(IST).date()
    stale_date = today_ist - timedelta(days=API_STALE_DAYS + 2)

    drivers_payload = [
        {"feature": "rsi_14", "shap": 0.14},
        {"feature": "fii_z_5d", "shap": -0.05},
    ]
    explanation_text = "Momentum and FII inflows support a positive 5-day outlook."

    tcs_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "trade_date": today_ist,
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "BUY",
                "confidence": Decimal("0.74"),
                "p_buy": Decimal("0.74"),
                "p_hold": Decimal("0.18"),
                "p_sell": Decimal("0.08"),
                "risk_score": Decimal("38.5"),
                "risk_rating": "Medium",
                "drivers": drivers_payload,
                "explanation": explanation_text,
                "model_version": "v20261218",
            }
        ]
    )
    infy_stale_df = pd.DataFrame(
        [
            {
                "symbol": "INFY",
                "trade_date": stale_date,
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "HOLD",
                "confidence": 0.55,
                "p_buy": 0.30,
                "p_hold": 0.55,
                "p_sell": 0.15,
                "risk_score": 25.0,
                "risk_rating": "Low",
                "drivers": [],
                "explanation": "Neutral setup.",
                "model_version": "v20261210",
            }
        ]
    )

    fake_store = _FakeSignalsStore(
        signals_by_symbol={"TCS": tcs_df, "INFY": infy_stale_df}
    )
    client = _make_client(fake_store)
    hdr = _auth_header(monkeypatch)

    resp = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=hdr)
    assert resp.status_code == 200
    body = resp.json()
    assert body["symbol"] == "TCS"
    assert body["signal"] == "BUY"
    assert body["confidence"] == 0.74
    assert body["p_buy"] == 0.74
    assert body["p_hold"] == 0.18
    assert body["p_sell"] == 0.08
    assert body["risk_score"] == 38.5
    assert body["risk_rating"] == "Medium"
    assert body["drivers"] == drivers_payload
    assert body["explanation"] == explanation_text
    assert body["horizon_days"] == SIGNAL_HORIZON_DAYS
    assert body["trade_date"] == today_ist.isoformat()
    assert body["model_version"] == "v20261218"
    assert body["is_stale"] is False
    assert body["disclaimer"] == SEBI_DISCLAIMER
    assert fake_store.closed is True

    stale_resp = client.get(f"{API_PREFIX}/stocks/INFY/signal", headers=hdr)
    assert stale_resp.status_code == 200
    assert stale_resp.json()["is_stale"] is True


def test_stock_signal_missing_returns_404_json(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_client(_FakeSignalsStore())
    hdr = _auth_header(monkeypatch)

    resp = client.get(f"{API_PREFIX}/stocks/JIOFIN/signal", headers=hdr)
    assert resp.status_code == 404
    assert resp.json() == {"error": "No signal for JIOFIN", "code": 404}


def test_stock_signal_requires_auth() -> None:
    client = _make_client(_FakeSignalsStore())
    resp = client.get(f"{API_PREFIX}/stocks/TCS/signal")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_stock_news_accepts_both_shapes_and_unscored_is_null() -> None:
    now_utc = datetime(2026, 12, 18, 9, 30, tzinfo=timezone.utc)
    docs = [
        # CONTEXT.md shape with nested FinBERT + VADER sentiment
        {
            "ticker": ["TCS", "INFY"],
            "headline": "TCS wins cloud deal",
            "summary": "Multi-year banking contract signed.",
            "published_ist": "2026-12-18T15:00:00+05:30",
            "source": "Livemint",
            "url": "https://example.com/1",
            "sentiment": {
                "finbert": {"label": "positive", "score": 0.82},
                "vader": {"compound": 0.45},
            },
        },
        # Legacy / mongo_store shape with NO sentiment key
        {
            "tickers": ["TCS.NS"],
            "title": "TCS Q3 preview",
            "content": "Analysts expect steady margins.",
            "published_at": now_utc,
            "source": "ET Markets",
            "url": "https://example.com/2",
        },
        # Explicit null/empty sentiment -> must become null, never 0
        {
            "ticker": "TCS",
            "headline": "TCS board meeting date",
            "summary": None,
            "published_ist": "2026-12-17T11:00:00+05:30",
            "source": "Business Standard",
            "url": "https://example.com/3",
            "sentiment": {},
        },
    ]

    client = _make_client(_FakeSignalsStore(news_by_symbol={"TCS": docs}))
    resp = client.get(f"{API_PREFIX}/stocks/TCS/news?limit=5")

    assert resp.status_code == 200
    body = resp.json()
    assert body["symbol"] == "TCS"
    assert body["count"] == 3

    a0, a1, a2 = body["articles"]
    assert a0["headline"] == "TCS wins cloud deal"
    assert a0["summary"] == "Multi-year banking contract signed."
    assert a0["tickers"] == ["TCS", "INFY"]
    assert a0["sentiment"] == {
        "finbert_score": 0.82,
        "finbert_label": "positive",
        "vader_compound": 0.45,
    }

    assert a1["headline"] == "TCS Q3 preview"
    assert a1["summary"] == "Analysts expect steady margins."
    assert a1["tickers"] == ["TCS"]
    assert a1["sentiment"] is None

    assert a2["sentiment"] is None


def test_stock_news_limit_above_50_returns_422() -> None:
    client = _make_client(_FakeSignalsStore())

    resp = client.get(f"{API_PREFIX}/stocks/TCS/news?limit=500")
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == 422
    assert "50" in body["error"]


def test_nifty_prediction_interval_clipping_nullable_narrative_and_stale() -> None:
    today_ist = datetime.now(IST).date()
    stale_date = today_ist - timedelta(days=API_STALE_DAYS + 4)

    # High prob_up + prob_std clips upper bound to 1.0; narrative=None
    df_fresh = pd.DataFrame(
        [
            {
                "trade_date": today_ist,
                "direction": "UP",
                "prob_up": Decimal("0.92"),
                "prob_std": Decimal("0.15"),
                "confidence": Decimal("0.92"),
                "drivers": [{"feature": "spx_ret_1d", "shap": 0.21}],
                "narrative": None,
                "model_version": "xgb_v1",
            }
        ]
    )
    client_fresh = _make_client(_FakeSignalsStore(nifty_df=df_fresh))
    resp = client_fresh.get(f"{API_PREFIX}/nifty/prediction")
    assert resp.status_code == 200
    body = resp.json()
    assert body["trade_date"] == today_ist.isoformat()
    assert body["direction"] == "UP"
    assert body["prob_up"] == 0.92
    assert body["confidence"] == 0.92
    assert body["interval"] == {"low": 0.77, "high": 1.0}
    assert body["narrative"] is None
    assert body["is_stale"] is False
    assert body["disclaimer"] == SEBI_DISCLAIMER

    # Low prob_up clips lower bound to 0.0; stale flag True; narrative populated
    df_stale = pd.DataFrame(
        [
            {
                "trade_date": stale_date,
                "direction": "DOWN",
                "prob_up": 0.05,
                "prob_std": 0.12,
                "confidence": 0.95,
                "drivers": [],
                "narrative": {"summary": "Global cues weak."},
                "model_version": "xgb_v1",
            }
        ]
    )
    client_stale = _make_client(_FakeSignalsStore(nifty_df=df_stale))
    resp_stale = client_stale.get(f"{API_PREFIX}/nifty/prediction")
    assert resp_stale.status_code == 200
    body_stale = resp_stale.json()
    assert body_stale["interval"] == {"low": 0.0, "high": 0.17}
    assert body_stale["narrative"] == {"summary": "Global cues weak."}
    assert body_stale["is_stale"] is True
