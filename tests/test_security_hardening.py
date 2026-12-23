"""
tests/test_security_hardening.py

Security hardening tests:
- Trusted client-IP forwarding (X-Client-IP honored only with matching X-Internal-API-Key)
- Stricter per-IP rate limits on POST /api/v1/auth/login and /auth/register
- Production startup refusal on missing/default/changeme secrets
- API_CORS_ORIGINS / WS_ALLOWED_ORIGINS derivation from DOMAIN
"""

from __future__ import annotations

import importlib
from collections.abc import Generator
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app
from src.api.rate_limit import (
    CLIENT_IP_HEADER,
    INTERNAL_API_KEY_HEADER,
    get_client_identifier,
)


class _StubAuthStore:
    def __init__(self) -> None:
        self._users: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        return self._users.get(email)

    def create_user(self, email: str, password_hash: str) -> dict[str, Any] | None:
        if email in self._users:
            return None
        user = {
            "id": self._next_id,
            "email": email,
            "password_hash": password_hash,
            "tier": "free",
            "is_active": True,
        }
        self._next_id += 1
        self._users[email] = user
        return user

    def close(self) -> None:
        pass


def _build_client(
    *,
    now: float = 1_700_000_000.0,
) -> tuple[TestClient, fakeredis.FakeRedis, _StubAuthStore]:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    store = _StubAuthStore()
    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=lambda: now,
    )

    def _override() -> Generator[_StubAuthStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override
    return TestClient(app, raise_server_exceptions=False), fake_redis, store


def _make_fake_request(headers: dict[str, str], peer_ip: str = "10.0.0.5") -> Any:
    class _Client:
        host = peer_ip

    class _Req:
        pass

    req = _Req()
    req.headers = headers
    req.client = _Client()
    return req


# ---------------------------------------------------------------------------
# Internal API key & X-Client-IP trust
# ---------------------------------------------------------------------------

def test_fake_client_ip_without_internal_key_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "s" * 40)
    req = _make_fake_request({CLIENT_IP_HEADER: "203.0.113.9"}, peer_ip="10.0.0.5")
    assert get_client_identifier(req) == "10.0.0.5"


def test_fake_client_ip_with_wrong_internal_key_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "s" * 40)
    req = _make_fake_request(
        {INTERNAL_API_KEY_HEADER: "wrong-key", CLIENT_IP_HEADER: "203.0.113.9"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req) == "10.0.0.5"


def test_client_ip_ignored_when_internal_key_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "")
    req = _make_fake_request(
        {INTERNAL_API_KEY_HEADER: "anything", CLIENT_IP_HEADER: "203.0.113.9"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req) == "10.0.0.5"


def test_client_ip_trusted_with_matching_internal_key(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "k" * 40
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", key)
    req = _make_fake_request(
        {INTERNAL_API_KEY_HEADER: key, CLIENT_IP_HEADER: "203.0.113.9"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req) == "203.0.113.9"

    # Rightmost entry wins for comma-separated values.
    req_multi = _make_fake_request(
        {INTERNAL_API_KEY_HEADER: key, CLIENT_IP_HEADER: "198.51.100.1, 203.0.113.42"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req_multi) == "203.0.113.42"


def test_malformed_client_ip_falls_back_to_peer(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "k" * 40
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", key)
    req = _make_fake_request(
        {INTERNAL_API_KEY_HEADER: key, CLIENT_IP_HEADER: "not-an-ip;evil"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req) == "10.0.0.5"


# ---------------------------------------------------------------------------
# Per-IP login & register rate limits (plus trusted IP bucket isolation)
# ---------------------------------------------------------------------------

def test_login_rate_limit_hits_429_and_ignores_spoofed_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "t" * 40
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", key)
    monkeypatch.setattr(settings, "AUTH_LOGIN_RATE_LIMIT_PER_MIN", 10)
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)

    client, _, _ = _build_client()
    statuses: list[int] = []
    for i in range(20):
        # Spoofed X-Client-IP WITHOUT X-Internal-API-Key must NOT evade the limit.
        resp = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "nobody@example.com", "password": "wrong-password"},
            headers={CLIENT_IP_HEADER: f"203.0.113.{i + 1}"},
        )
        statuses.append(resp.status_code)

    assert statuses[:10] == [401] * 10
    assert statuses[10:] == [429] * 10
    last = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": "nobody@example.com", "password": "wrong-password"},
    )
    assert last.status_code == 429
    assert "Retry-After" in last.headers
    assert last.json()["code"] == 429

    # A different visitor IP accompanied by the matching INTERNAL_API_KEY gets its own bucket.
    other = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": "nobody@example.com", "password": "wrong-password"},
        headers={
            INTERNAL_API_KEY_HEADER: key,
            CLIENT_IP_HEADER: "198.51.100.77",
        },
    )
    assert other.status_code == 401


def test_register_rate_limit_hits_429(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "r" * 40
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", key)
    monkeypatch.setattr(settings, "AUTH_REGISTER_RATE_LIMIT_PER_MIN", 5)
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)

    client, _, _ = _build_client()
    headers = {INTERNAL_API_KEY_HEADER: key, CLIENT_IP_HEADER: "198.51.100.20"}
    statuses = [
        client.post(
            f"{API_PREFIX}/auth/register",
            json={"email": f"u{i}@example.com", "password": "StrongPassword123!"},
            headers=headers,
        ).status_code
        for i in range(6)
    ]
    assert statuses[:5] == [201] * 5
    assert statuses[5] == 429


# ---------------------------------------------------------------------------
# Production secret guard & DOMAIN-derived origins
# ---------------------------------------------------------------------------

def test_production_secret_guard_refuses_weak_or_default_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "JWT_SECRET", "a" * 40)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "b" * 40)
    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", "changeme")
    monkeypatch.setattr(settings, "MONGO_PASSWORD", "CHANGE_ME_mongo")
    monkeypatch.setattr(settings, "REDIS_PASSWORD", "strong-redis-secret-1234567890")
    monkeypatch.delenv("AIRFLOW_DB_PASSWORD", raising=False)
    monkeypatch.delenv("AIRFLOW__API_AUTH__JWT_SECRET", raising=False)
    monkeypatch.delenv("_AIRFLOW_WWW_USER_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="POSTGRES_PASSWORD") as exc_info:
        settings.require_production_secrets()
    msg = str(exc_info.value)
    assert "MONGO_PASSWORD" in msg
    assert "changeme" not in msg  # Never leak secret values.

    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", "strong-pg-secret-1234567890")
    monkeypatch.setattr(settings, "MONGO_PASSWORD", "strong-mongo-secret-1234567890")
    settings.require_production_secrets()

    # Short / missing INTERNAL_API_KEY rejected in production.
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "too-short")
    with pytest.raises(ValueError, match="INTERNAL_API_KEY"):
        settings.require_production_secrets()

    # No-op in development.
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", "changeme")
    settings.require_production_secrets()


def test_cors_and_ws_origins_derived_from_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        monkeypatch.setenv("DOMAIN", "arthion.example.com")
        monkeypatch.delenv("API_CORS_ORIGINS", raising=False)
        monkeypatch.delenv("WS_ALLOWED_ORIGINS", raising=False)
        reloaded = importlib.reload(settings)
        assert reloaded.API_CORS_ORIGINS == ["https://arthion.example.com"]
        assert reloaded.WS_ALLOWED_ORIGINS == ["https://arthion.example.com"]

        monkeypatch.setenv("DOMAIN", ":80")
        reloaded = importlib.reload(settings)
        assert reloaded.API_CORS_ORIGINS == ["http://localhost", "http://127.0.0.1"]
        assert reloaded.WS_ALLOWED_ORIGINS == ["http://localhost", "http://127.0.0.1"]

        monkeypatch.setenv("DOMAIN", "arthion.example.com")
        monkeypatch.setenv("API_CORS_ORIGINS", "https://custom.example.com")
        reloaded = importlib.reload(settings)
        assert reloaded.API_CORS_ORIGINS == ["https://custom.example.com"]
        assert reloaded.WS_ALLOWED_ORIGINS == ["https://custom.example.com"]
    finally:
        monkeypatch.undo()
        importlib.reload(settings)
