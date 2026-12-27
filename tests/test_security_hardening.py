"""
tests/test_security_hardening.py

Local auth rate-limiting tests:
- Stricter per-IP rate limits on POST /api/v1/auth/login and /auth/register
- Spoofed X-Client-IP headers are always ignored (peer IP used directly)
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app
from src.api.rate_limit import get_client_identifier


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


def test_client_identifier_ignores_forwarded_headers() -> None:
    req = _make_fake_request(
        {"X-Client-IP": "203.0.113.9", "X-Forwarded-For": "198.51.100.1"},
        peer_ip="10.0.0.5",
    )
    assert get_client_identifier(req) == "10.0.0.5"


def test_login_rate_limit_hits_429_and_ignores_spoofed_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_LOGIN_RATE_LIMIT_PER_MIN", 10)
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)

    client, _, _ = _build_client()
    statuses: list[int] = []
    for i in range(20):
        resp = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "nobody@example.com", "password": "wrong-password"},
            headers={"X-Client-IP": f"203.0.113.{i + 1}"},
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


def test_register_rate_limit_hits_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_REGISTER_RATE_LIMIT_PER_MIN", 5)
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)

    client, _, _ = _build_client()
    statuses = [
        client.post(
            f"{API_PREFIX}/auth/register",
            json={"email": f"u{i}@example.com", "password": "StrongPassword123!"},
        ).status_code
        for i in range(6)
    ]
    assert statuses[:5] == [201] * 5
    assert statuses[5] == 429
