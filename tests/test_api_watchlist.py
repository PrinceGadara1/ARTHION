"""
tests/test_api_watchlist.py

Offline FastAPI tests for per-user watchlist endpoints (B7) using an
in-memory fake DataStore and fakeredis.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, datetime, timezone
from typing import Any

import fakeredis
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app
from src.api.routers import auth as auth_router_mod
from src.api.routers.watchlist import WATCHLIST_MAX_ITEMS
from src.api.schemas import VALID_SYMBOLS

_TEST_SECRET = "w" * 48


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeWatchlistStore:
    def __init__(self) -> None:
        self._next_id = 1
        self._by_id: dict[int, dict[str, Any]] = {}
        self._by_email: dict[str, int] = {}
        self._watchlist: dict[int, dict[str, datetime]] = {}
        self._closes_df = pd.DataFrame()
        self._signals_df = pd.DataFrame()

    def create_user(self, email: str, password_hash: str) -> dict[str, Any] | None:
        clean = email.strip().lower()
        if clean in self._by_email:
            return None
        row = {
            "id": self._next_id,
            "email": clean,
            "password_hash": password_hash,
            "tier": "free",
            "is_active": True,
            "created_at": datetime.now(timezone.utc),
        }
        self._by_id[self._next_id] = row
        self._by_email[clean] = self._next_id
        self._next_id += 1
        return dict(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        uid = self._by_email.get(email.strip().lower())
        return dict(self._by_id[uid]) if uid is not None else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        row = self._by_id.get(int(user_id))
        return dict(row) if row is not None else None

    def get_watchlist(self, user_id: int) -> list[dict[str, Any]]:
        entries = self._watchlist.get(int(user_id), {})
        ordered = sorted(entries.items(), key=lambda pair: (pair[1], pair[0]))
        return [{"symbol": sym, "added_at": ts} for sym, ts in ordered]

    def add_watchlist_item(self, user_id: int, symbol: str) -> bool:
        clean = symbol.strip().upper().removesuffix(".NS")
        bucket = self._watchlist.setdefault(int(user_id), {})
        if clean in bucket:
            return False
        bucket[clean] = datetime.now(timezone.utc)
        return True

    def remove_watchlist_item(self, user_id: int, symbol: str) -> bool:
        clean = symbol.strip().upper().removesuffix(".NS")
        bucket = self._watchlist.get(int(user_id), {})
        return bucket.pop(clean, None) is not None

    def get_latest_closes(self) -> pd.DataFrame:
        return self._closes_df.copy()

    def get_latest_signals(self, _horizon: int | None = None) -> pd.DataFrame:
        return self._signals_df.copy()

    def close(self) -> None:
        pass


@pytest.fixture
def watchlist_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)
    monkeypatch.setattr(auth_router_mod, "_dummy_password_hash", None)

    store = _FakeWatchlistStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    clock = _FakeClock()

    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=clock,
    )

    def _override_store() -> Generator[_FakeWatchlistStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override_store
    client = TestClient(app)
    return client, store


def _auth_header(client: TestClient, email: str, password: str = "Passw0rd!x") -> dict[str, str]:
    reg = client.post(
        f"{API_PREFIX}/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    tok = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": email, "password": password},
    )
    assert tok.status_code == 200
    return {"Authorization": f"Bearer {tok.json()['access_token']}"}


def test_watchlist_requires_auth(watchlist_env) -> None:
    client, _store = watchlist_env

    for method, path in [
        ("GET", f"{API_PREFIX}/watchlist"),
        ("GET", f"{API_PREFIX}/watchlist/quotes"),
        ("PUT", f"{API_PREFIX}/watchlist/TCS"),
        ("DELETE", f"{API_PREFIX}/watchlist/TCS"),
    ]:
        resp = client.request(method, path)
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"


def test_add_twice_creates_single_row_and_normalizes_symbol(watchlist_env) -> None:
    client, _store = watchlist_env
    headers = _auth_header(client, "alice@example.com")

    first = client.put(f"{API_PREFIX}/watchlist/tcs.ns", headers=headers)
    assert first.status_code == 201
    assert first.json() == {"symbol": "TCS", "added": True}

    second = client.put(f"{API_PREFIX}/watchlist/TCS", headers=headers)
    assert second.status_code == 200
    assert second.json() == {"symbol": "TCS", "added": False}

    listing = client.get(f"{API_PREFIX}/watchlist", headers=headers)
    assert listing.status_code == 200
    body = listing.json()
    assert body["count"] == 1
    assert [item["symbol"] for item in body["items"]] == ["TCS"]
    assert body["items"][0]["added_at"] is not None


def test_remove_absent_and_present_return_204(watchlist_env) -> None:
    client, _store = watchlist_env
    headers = _auth_header(client, "alice@example.com")

    absent = client.delete(f"{API_PREFIX}/watchlist/TCS", headers=headers)
    assert absent.status_code == 204

    assert client.put(f"{API_PREFIX}/watchlist/TCS", headers=headers).status_code == 201
    present = client.delete(f"{API_PREFIX}/watchlist/TCS", headers=headers)
    assert present.status_code == 204

    listing = client.get(f"{API_PREFIX}/watchlist", headers=headers)
    assert listing.status_code == 200
    assert listing.json() == {"count": 0, "items": []}


def test_unknown_symbol_returns_404(watchlist_env) -> None:
    client, _store = watchlist_env
    headers = _auth_header(client, "alice@example.com")

    put_resp = client.put(f"{API_PREFIX}/watchlist/NOTREAL", headers=headers)
    assert put_resp.status_code == 404
    assert put_resp.json()["code"] == 404

    del_resp = client.delete(f"{API_PREFIX}/watchlist/NOTREAL", headers=headers)
    assert del_resp.status_code == 404
    assert del_resp.json()["code"] == 404


def test_watchlist_isolated_per_user(watchlist_env) -> None:
    client, _store = watchlist_env
    alice = _auth_header(client, "alice@example.com")
    bob = _auth_header(client, "bob@example.com")

    assert client.put(f"{API_PREFIX}/watchlist/TCS", headers=alice).status_code == 201
    assert client.put(f"{API_PREFIX}/watchlist/RELIANCE", headers=bob).status_code == 201

    alice_list = client.get(f"{API_PREFIX}/watchlist", headers=alice).json()
    bob_list = client.get(f"{API_PREFIX}/watchlist", headers=bob).json()
    assert [i["symbol"] for i in alice_list["items"]] == ["TCS"]
    assert [i["symbol"] for i in bob_list["items"]] == ["RELIANCE"]

    # Bob deleting Alice's symbol is a no-op for Alice.
    assert client.delete(f"{API_PREFIX}/watchlist/TCS", headers=bob).status_code == 204
    alice_after = client.get(f"{API_PREFIX}/watchlist", headers=alice).json()
    assert [i["symbol"] for i in alice_after["items"]] == ["TCS"]


def test_watchlist_cap_rejects_51st_item(watchlist_env) -> None:
    client, store = watchlist_env
    alice = _auth_header(client, "alice@example.com")

    all_symbols = sorted(VALID_SYMBOLS)
    existing_symbol = all_symbols[0]
    overflow_symbol = all_symbols[1]
    assert WATCHLIST_MAX_ITEMS == 50

    # Seed exactly 50 entries: existing_symbol plus 49 distinct placeholders
    # (NIFTY_50_TICKERS has exactly 50 valid tickers, so we simulate being at cap).
    now = datetime.now(timezone.utc)
    store._watchlist[1] = {
        existing_symbol: now,
        **{f"SEED{i:02d}": now for i in range(WATCHLIST_MAX_ITEMS - 1)},
    }

    # Idempotent PUT of an existing symbol at cap still succeeds with 200.
    repeat = client.put(f"{API_PREFIX}/watchlist/{existing_symbol}", headers=alice)
    assert repeat.status_code == 200
    assert repeat.json() == {"symbol": existing_symbol, "added": False}

    # Adding a 51st distinct symbol is rejected.
    rejected = client.put(f"{API_PREFIX}/watchlist/{overflow_symbol}", headers=alice)
    assert rejected.status_code == 409
    assert rejected.json()["code"] == 409
    assert len(store.get_watchlist(1)) == WATCHLIST_MAX_ITEMS


def test_watchlist_quotes_join(watchlist_env) -> None:
    client, store = watchlist_env
    alice = _auth_header(client, "alice@example.com")

    # Empty watchlist returns empty quotes without error.
    empty = client.get(f"{API_PREFIX}/watchlist/quotes", headers=alice)
    assert empty.status_code == 200
    assert empty.json() == {"count": 0, "items": []}

    today = date(2026, 12, 21)
    store._closes_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "trade_date": today,
                "close": 4120.5,
                "prev_close": 4000.0,
            },
            {
                "symbol": "RELIANCE",
                "trade_date": today,
                "close": 1250.0,
                "prev_close": 1250.0,
            },
        ]
    )
    store._signals_df = pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "trade_date": today,
                "horizon_days": settings.SIGNAL_HORIZON_DAYS,
                "signal": "BUY",
                "confidence": 0.72,
                "risk_rating": "Medium",
            }
        ]
    )

    assert client.put(f"{API_PREFIX}/watchlist/TCS", headers=alice).status_code == 201
    assert client.put(f"{API_PREFIX}/watchlist/INFY", headers=alice).status_code == 201

    resp = client.get(f"{API_PREFIX}/watchlist/quotes", headers=alice)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2

    by_sym = {item["symbol"]: item for item in body["items"]}
    tcs = by_sym["TCS"]
    assert tcs["close"] == 4120.5
    assert tcs["day_change_pct"] == pytest.approx((4120.5 - 4000.0) / 4000.0 * 100, rel=1e-4)
    assert tcs["signal"] == "BUY"
    assert tcs["confidence"] == 0.72
    assert tcs["risk_rating"] == "Medium"
    assert tcs["added_at"] is not None

    # Symbol with no close/signal rows stays in result with null quote fields.
    infy = by_sym["INFY"]
    assert infy["close"] is None
    assert infy["day_change_pct"] is None
    assert infy["signal"] is None
    assert infy["confidence"] is None
    assert infy["risk_rating"] is None
