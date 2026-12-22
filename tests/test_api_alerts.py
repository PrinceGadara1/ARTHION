"""
tests/test_api_alerts.py

Offline FastAPI tests for price alert endpoints (B8) using a fake store and fakeredis.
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

_TEST_SECRET = "a" * 48


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeAlertsStore:
    def __init__(self) -> None:
        self._next_user_id = 1
        self._next_alert_id = 1
        self._users: dict[int, dict[str, Any]] = {}
        self._users_by_email: dict[str, int] = {}
        self._alerts: dict[int, dict[str, Any]] = {}
        self._closes_df = pd.DataFrame(
            [
                {
                    "symbol": "TCS",
                    "trade_date": date(2026, 12, 21),
                    "close": 4000.0,
                    "prev_close": 3950.0,
                },
                {
                    "symbol": "INFY",
                    "trade_date": date(2026, 12, 21),
                    "close": 1800.0,
                    "prev_close": 1790.0,
                },
                {
                    "symbol": "RELIANCE",
                    "trade_date": date(2026, 12, 21),
                    "close": 1300.0,
                    "prev_close": 1290.0,
                },
            ]
        )
        self._signals_df = pd.DataFrame()

    def create_user(self, email: str, password_hash: str) -> dict[str, Any] | None:
        clean = email.strip().lower()
        if clean in self._users_by_email:
            return None
        row = {
            "id": self._next_user_id,
            "email": clean,
            "password_hash": password_hash,
            "tier": "free",
            "is_active": True,
            "created_at": datetime.now(timezone.utc),
        }
        self._users[self._next_user_id] = row
        self._users_by_email[clean] = self._next_user_id
        self._next_user_id += 1
        return dict(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        uid = self._users_by_email.get(email.strip().lower())
        return dict(self._users[uid]) if uid is not None else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def set_user_tier(self, email: str, tier: str) -> bool:
        uid = self._users_by_email.get(email.strip().lower())
        if uid is None:
            return False
        self._users[uid]["tier"] = tier
        return True

    def get_latest_closes(self) -> pd.DataFrame:
        return self._closes_df.copy()

    def get_latest_signals(self, _horizon: int | None = None) -> pd.DataFrame:
        return self._signals_df.copy()

    def list_alerts(self, user_id: int) -> list[dict[str, Any]]:
        rows = [dict(r) for r in self._alerts.values() if r["user_id"] == int(user_id)]
        return sorted(rows, key=lambda r: (r["created_at"], r["id"]), reverse=True)

    def get_alert_by_id(self, user_id: int, alert_id: int) -> dict[str, Any] | None:
        row = self._alerts.get(int(alert_id))
        if row is None or row["user_id"] != int(user_id):
            return None
        return dict(row)

    def count_active_alerts(self, user_id: int) -> int:
        return sum(
            1
            for r in self._alerts.values()
            if r["user_id"] == int(user_id) and r["status"] == "active"
        )

    def create_alert(
        self,
        user_id: int,
        symbol: str,
        direction: str,
        target_price: float,
    ) -> dict[str, Any]:
        row = {
            "id": self._next_alert_id,
            "user_id": int(user_id),
            "symbol": symbol.strip().upper().removesuffix(".NS"),
            "direction": direction,
            "target_price": float(target_price),
            "status": "active",
            "created_at": datetime.now(timezone.utc),
            "triggered_at": None,
            "triggered_price": None,
        }
        self._alerts[self._next_alert_id] = row
        self._next_alert_id += 1
        return dict(row)

    def update_alert_status(
        self,
        user_id: int,
        alert_id: int,
        status: str,
    ) -> dict[str, Any] | None:
        row = self._alerts.get(int(alert_id))
        if row is None or row["user_id"] != int(user_id):
            return None
        row["status"] = status
        if status == "active":
            row["triggered_at"] = None
            row["triggered_price"] = None
        return dict(row)

    def delete_alert(self, user_id: int, alert_id: int) -> bool:
        row = self._alerts.get(int(alert_id))
        if row is None or row["user_id"] != int(user_id):
            return False
        del self._alerts[int(alert_id)]
        return True

    def close(self) -> None:
        pass


@pytest.fixture
def alerts_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)
    monkeypatch.setattr(settings, "ALERT_LIMIT_FREE", 3)
    monkeypatch.setattr(settings, "ALERT_LIMIT_PREMIUM", 25)
    monkeypatch.setattr(auth_router_mod, "_dummy_password_hash", None)

    store = _FakeAlertsStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    clock = _FakeClock()

    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=clock,
    )

    def _override_store() -> Generator[_FakeAlertsStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override_store
    client = TestClient(app)
    return client, store


def _auth_header(client: TestClient, email: str, password: str = "Passw0rd!x") -> dict[str, str]:
    assert client.post(
        f"{API_PREFIX}/auth/register",
        json={"email": email, "password": password},
    ).status_code == 201
    tok = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": email, "password": password},
    )
    assert tok.status_code == 200
    return {"Authorization": f"Bearer {tok.json()['access_token']}"}


def test_alerts_require_auth(alerts_env) -> None:
    client, _store = alerts_env

    for method, path, kwargs in [
        ("GET", f"{API_PREFIX}/alerts", {}),
        (
            "POST",
            f"{API_PREFIX}/alerts",
            {"json": {"symbol": "TCS", "direction": "above", "target_price": 4200}},
        ),
        ("PATCH", f"{API_PREFIX}/alerts/1", {"json": {"status": "cancelled"}}),
        ("DELETE", f"{API_PREFIX}/alerts/1", {}),
    ]:
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"


def test_alert_tier_limits_cancel_and_rearm(alerts_env) -> None:
    client, store = alerts_env
    alice = _auth_header(client, "alice@example.com")

    created_ids = []
    for price in (4100, 4200, 4300):
        resp = client.post(
            f"{API_PREFIX}/alerts",
            headers=alice,
            json={"symbol": "tcs.ns", "direction": "above", "target_price": price},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["symbol"] == "TCS"
        assert body["status"] == "active"
        created_ids.append(body["id"])

    # 4th active alert on free tier -> 403
    blocked = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "TCS", "direction": "below", "target_price": 3900},
    )
    assert blocked.status_code == 403
    assert blocked.json()["error"] == "Alert limit reached"

    # Cancel one -> active_count drops to 2, new create succeeds.
    cancelled = client.patch(
        f"{API_PREFIX}/alerts/{created_ids[0]}",
        headers=alice,
        json={"status": "cancelled"},
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    replacement = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "INFY", "direction": "above", "target_price": 1900},
    )
    assert replacement.status_code == 201

    # Re-arming cancelled alert when already at 3 active -> 403.
    rearm_blocked = client.patch(
        f"{API_PREFIX}/alerts/{created_ids[0]}",
        headers=alice,
        json={"status": "active"},
    )
    assert rearm_blocked.status_code == 403
    assert rearm_blocked.json()["error"] == "Alert limit reached"

    # Upgrading to premium immediately raises live DB tier limit to 25.
    assert store.set_user_tier("alice@example.com", "premium") is True
    rearmed = client.patch(
        f"{API_PREFIX}/alerts/{created_ids[0]}",
        headers=alice,
        json={"status": "active"},
    )
    assert rearmed.status_code == 200
    assert rearmed.json()["status"] == "active"

    listing = client.get(f"{API_PREFIX}/alerts", headers=alice).json()
    assert listing["count"] == 4
    assert listing["active_count"] == 4
    assert listing["limit"] == 25


def test_alert_ownership_isolation(alerts_env) -> None:
    client, _store = alerts_env
    alice = _auth_header(client, "alice@example.com")
    bob = _auth_header(client, "bob@example.com")

    created = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "TCS", "direction": "above", "target_price": 4200},
    )
    assert created.status_code == 201
    alert_id = created.json()["id"]

    # Bob cannot see, cancel, or delete Alice's alert.
    assert client.get(f"{API_PREFIX}/alerts", headers=bob).json()["count"] == 0
    assert (
        client.patch(
            f"{API_PREFIX}/alerts/{alert_id}",
            headers=bob,
            json={"status": "cancelled"},
        ).status_code
        == 404
    )
    assert client.delete(f"{API_PREFIX}/alerts/{alert_id}", headers=bob).status_code == 404

    # Alice still owns her active alert and can delete it.
    alice_items = client.get(f"{API_PREFIX}/alerts", headers=alice).json()["items"]
    assert len(alice_items) == 1 and alice_items[0]["status"] == "active"
    assert client.delete(f"{API_PREFIX}/alerts/{alert_id}", headers=alice).status_code == 204
    assert client.get(f"{API_PREFIX}/alerts", headers=alice).json()["count"] == 0


def test_target_price_sanity_and_symbol_validation(alerts_env) -> None:
    client, _store = alerts_env
    alice = _auth_header(client, "alice@example.com")

    # TCS latest close is 4000 -> valid range is [800, 20000].
    too_low = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "TCS", "direction": "below", "target_price": 3},
    )
    assert too_low.status_code == 422

    too_high = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "TCS", "direction": "above", "target_price": 25000},
    )
    assert too_high.status_code == 422

    non_positive = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "TCS", "direction": "above", "target_price": 0},
    )
    assert non_positive.status_code == 422

    unknown = client.post(
        f"{API_PREFIX}/alerts",
        headers=alice,
        json={"symbol": "NOTREAL", "direction": "above", "target_price": 100},
    )
    assert unknown.status_code == 404

    # Exact boundaries accepted.
    assert (
        client.post(
            f"{API_PREFIX}/alerts",
            headers=alice,
            json={"symbol": "TCS", "direction": "below", "target_price": 800},
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"{API_PREFIX}/alerts",
            headers=alice,
            json={"symbol": "TCS", "direction": "above", "target_price": 20000},
        ).status_code
        == 201
    )
