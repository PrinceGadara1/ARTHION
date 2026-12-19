"""
tests/test_api_auth.py

Offline FastAPI tests for Step 3.2 auth endpoints and dependencies
(fake in-memory user store + fakeredis + injected clock).
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from typing import Any

import fakeredis
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_optional_user, get_store, require_premium, require_user
from src.api.main import create_app
from src.api.routers import auth as auth_router_mod

_TEST_SECRET = "s" * 48


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeUserStore:
    def __init__(self) -> None:
        self._next_id = 1
        self._by_id: dict[int, dict[str, Any]] = {}
        self._by_email: dict[str, int] = {}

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

    def set_user_tier(self, email: str, tier: str) -> bool:
        uid = self._by_email.get(email.strip().lower())
        if uid is None:
            return False
        self._by_id[uid]["tier"] = tier
        return True

    def close(self) -> None:
        pass


@pytest.fixture
def auth_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)
    monkeypatch.setattr(auth_router_mod, "_dummy_password_hash", None)

    store = _FakeUserStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    clock = _FakeClock()

    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=clock,
    )

    def _override_store() -> Generator[_FakeUserStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override_store

    @app.get("/_test/optional")
    def _opt(user: dict[str, Any] | None = Depends(get_optional_user)) -> dict[str, Any]:
        return {"authenticated": user is not None, "tier": user["tier"] if user else None}

    @app.get("/_test/protected")
    def _prot(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        return {"id": user["id"], "tier": user["tier"]}

    @app.get("/_test/premium")
    def _prem(user: dict[str, Any] = Depends(require_premium)) -> dict[str, Any]:
        return {"id": user["id"], "tier": user["tier"]}

    client = TestClient(app)
    return client, store, fake_redis, clock


def _register(client: TestClient, email: str = "Alice@Example.com", password: str = "Passw0rd!x"):
    return client.post(
        f"{API_PREFIX}/auth/register",
        json={"email": email, "password": password},
    )


def _login(client: TestClient, email: str = "alice@example.com", password: str = "Passw0rd!x"):
    return client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": email, "password": password},
    )


def test_register_login_me_flow(auth_env) -> None:
    client, _store, _redis, _clock = auth_env

    reg = _register(client)
    assert reg.status_code == 201
    assert reg.json() == {"id": 1, "email": "alice@example.com", "tier": "free"}

    log = _login(client, email="ALICE@example.com")
    assert log.status_code == 200
    tokens = log.json()
    assert tokens["token_type"] == "bearer"
    assert tokens["expires_in"] == settings.ACCESS_TOKEN_MINUTES * 60
    assert tokens["access_token"]
    assert tokens["refresh_token"]

    me = client.get(
        f"{API_PREFIX}/auth/me",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert me.status_code == 200
    assert me.json() == {"id": 1, "email": "alice@example.com", "tier": "free"}


def test_register_duplicate_returns_409_and_validation_422(auth_env) -> None:
    client, _store, _redis, _clock = auth_env

    assert _register(client, email="dup@example.com").status_code == 201
    dup = _register(client, email="DUP@example.com")
    assert dup.status_code == 409
    assert dup.json() == {"error": "Email already registered", "code": 409}

    assert _register(client, email="not-an-email").status_code == 422
    assert _register(client, email="short@example.com", password="short").status_code == 422
    assert _register(client, email="long@example.com", password="a" * 73).status_code == 422
    assert _register(client, email="utf8@example.com", password="🔐" * 19).status_code == 422


def test_login_enumeration_safe_and_runs_dummy_verify(auth_env, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _store, _redis, _clock = auth_env
    assert _register(client).status_code == 201

    calls = 0
    real_verify = auth_router_mod.verify_password

    def _counting_verify(password: str, password_hash: str) -> bool:
        nonlocal calls
        calls += 1
        return real_verify(password, password_hash)

    monkeypatch.setattr(auth_router_mod, "verify_password", _counting_verify)

    wrong_pw = _login(client, email="alice@example.com", password="WrongPassword!")
    assert wrong_pw.status_code == 401
    assert calls == 1

    unknown_email = _login(client, email="nobody@example.com", password="WrongPassword!")
    assert unknown_email.status_code == 401
    assert calls == 2

    assert wrong_pw.json() == unknown_email.json() == {"error": "Invalid credentials", "code": 401}


def test_refresh_rotation_invalidates_old_token(auth_env) -> None:
    client, _store, _redis, _clock = auth_env
    assert _register(client).status_code == 201
    first = _login(client).json()

    rotated = client.post(
        f"{API_PREFIX}/auth/refresh",
        json={"refresh_token": first["refresh_token"]},
    )
    assert rotated.status_code == 200
    second = rotated.json()
    assert second["refresh_token"] != first["refresh_token"]

    reuse = client.post(
        f"{API_PREFIX}/auth/refresh",
        json={"refresh_token": first["refresh_token"]},
    )
    assert reuse.status_code == 401
    assert reuse.json()["code"] == 401


def test_logout_blacklists_access_and_deletes_refresh(auth_env) -> None:
    client, _store, _redis, _clock = auth_env
    assert _register(client).status_code == 201
    pair = _login(client).json()
    headers = {"Authorization": f"Bearer {pair['access_token']}"}

    resp = client.post(
        f"{API_PREFIX}/auth/logout",
        headers=headers,
        json={"refresh_token": pair["refresh_token"]},
    )
    assert resp.status_code == 204

    me_after = client.get(f"{API_PREFIX}/auth/me", headers=headers)
    assert me_after.status_code == 401

    refresh_after = client.post(
        f"{API_PREFIX}/auth/refresh",
        json={"refresh_token": pair["refresh_token"]},
    )
    assert refresh_after.status_code == 401


def test_require_premium_reads_live_db_tier(auth_env) -> None:
    client, store, _redis, _clock = auth_env
    assert _register(client).status_code == 201
    pair = _login(client).json()
    headers = {"Authorization": f"Bearer {pair['access_token']}"}

    denied = client.get("/_test/premium", headers=headers)
    assert denied.status_code == 403
    assert denied.json() == {"error": "Premium subscription required", "code": 403}

    # Upgrade in DB: the same existing access token immediately gains premium access
    assert store.set_user_tier("alice@example.com", "premium") is True
    allowed = client.get("/_test/premium", headers=headers)
    assert allowed.status_code == 200
    assert allowed.json() == {"id": 1, "tier": "premium"}

    # Downgrade in DB: the same existing access token immediately loses premium access
    assert store.set_user_tier("alice@example.com", "free") is True
    denied_again = client.get("/_test/premium", headers=headers)
    assert denied_again.status_code == 403


def test_auth_deps_missing_bad_header_and_inactive_user(auth_env) -> None:
    client, store, _redis, _clock = auth_env

    # get_optional_user: no header -> None, bad header -> 401
    assert client.get("/_test/optional").json() == {"authenticated": False, "tier": None}
    bad_hdr = client.get("/_test/optional", headers={"Authorization": "Basic abc"})
    assert bad_hdr.status_code == 401
    assert bad_hdr.headers.get("www-authenticate") == "Bearer"

    # require_user: no header -> 401 with Bearer challenge
    missing = client.get("/_test/protected")
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    # Inactive user -> 401 on login and existing token
    assert _register(client).status_code == 201
    pair = _login(client).json()
    store._by_id[1]["is_active"] = False
    assert _login(client).status_code == 401
    assert (
        client.get(
            f"{API_PREFIX}/auth/me",
            headers={"Authorization": f"Bearer {pair['access_token']}"},
        ).status_code
        == 401
    )


def test_ws_ticket_requires_auth_and_stores_redis_key(auth_env) -> None:
    client, _store, fake_redis, _clock = auth_env

    anon = client.post(f"{API_PREFIX}/auth/ws-ticket")
    assert anon.status_code == 401
    assert anon.headers.get("www-authenticate") == "Bearer"

    assert _register(client).status_code == 201
    pair = _login(client).json()
    resp = client.post(
        f"{API_PREFIX}/auth/ws-ticket",
        headers={"Authorization": f"Bearer {pair['access_token']}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    ticket = body["ticket"]
    assert isinstance(ticket, str) and len(ticket) >= 32
    assert body["expires_in"] == settings.WS_TICKET_TTL_SECONDS

    key = f"wsticket:{ticket}"
    assert fake_redis.get(key) == "1"
    ttl = fake_redis.ttl(key)
    assert 0 < ttl <= settings.WS_TICKET_TTL_SECONDS
