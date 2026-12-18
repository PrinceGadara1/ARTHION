"""
tests/test_api_rate_limit.py

Rate limiter tests using fakeredis: 100 ok + 101st 429, client isolation,
clock-injected 60s window rollover (no sleep), /health exemption, and
fail-open with warning log when Redis raises.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Generator

import fakeredis
import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX, API_RATE_LIMIT_PER_MIN
from src.api.deps import get_store
from src.api.main import create_app


class _DummyStore:
    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def check_connection(self) -> dict:
        return {
            "postgres": {"server_version": "PostgreSQL 16.4"},
            "mongodb": {"status": "connected"},
            "redis": {"status": "connected"},
        }

    def close(self) -> None:
        pass


def _build_client(
    *,
    redis_client_factory,
    clock,
    client_host: str = "10.0.0.1",
) -> TestClient:
    app = create_app(redis_client_factory=redis_client_factory, rate_limit_clock=clock)

    def _override() -> Generator[_DummyStore, None, None]:
        yield _DummyStore()

    app.dependency_overrides[get_store] = _override
    return TestClient(app, client=(client_host, 50000))


def test_rate_limit_100_ok_101st_429_and_headers() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]  # window = 28333333, reset = 28333334 * 60 = 1700000040
    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.1",
    )

    limit = API_RATE_LIMIT_PER_MIN
    expected_window = int(now[0] // 60)
    expected_reset = str((expected_window + 1) * 60)

    for idx in range(1, limit + 1):
        resp = client.get(f"{API_PREFIX}/stocks")
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == str(limit)
        assert resp.headers["X-RateLimit-Remaining"] == str(limit - idx)
        assert resp.headers["X-RateLimit-Reset"] == expected_reset

    # 101st request is rejected with 429 + Retry-After
    over = client.get(f"{API_PREFIX}/stocks")
    assert over.status_code == 429
    assert over.json() == {"error": "Rate limit exceeded", "code": 429}
    assert over.headers["X-RateLimit-Limit"] == str(limit)
    assert over.headers["X-RateLimit-Remaining"] == "0"
    assert over.headers["X-RateLimit-Reset"] == expected_reset
    assert int(over.headers["Retry-After"]) >= 1

    # Verify Redis key format and TTL
    redis_key = f"rl:10.0.0.1:{expected_window}"
    assert int(fake_redis.get(redis_key)) == limit + 1
    assert 0 < fake_redis.ttl(redis_key) <= 60


def test_rate_limit_isolates_clients_and_exempts_health() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client_a = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.1",
    )
    client_b = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.2",
    )

    # Exhaust client_a
    for _ in range(API_RATE_LIMIT_PER_MIN):
        assert client_a.get(f"{API_PREFIX}/stocks").status_code == 200
    assert client_a.get(f"{API_PREFIX}/stocks").status_code == 429

    # Different peer IP client is unaffected
    other = client_b.get(f"{API_PREFIX}/stocks")
    assert other.status_code == 200
    assert other.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)

    # /health is exempt even for the rate-limited client
    health_resp = client_a.get(f"{API_PREFIX}/health")
    assert health_resp.status_code == 200
    assert "X-RateLimit-Limit" not in health_resp.headers


def test_rate_limit_window_rollover_with_injected_clock() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.3",
    )

    for _ in range(API_RATE_LIMIT_PER_MIN):
        assert client.get(f"{API_PREFIX}/stocks").status_code == 200
    assert client.get(f"{API_PREFIX}/stocks").status_code == 429

    # Advance clock into next 60s window (no sleep)
    now[0] += 60.0
    after_rollover = client.get(f"{API_PREFIX}/stocks")
    assert after_rollover.status_code == 200
    assert after_rollover.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)


def test_rate_limit_ignores_rotating_arbitrary_x_api_key_and_forwarded_headers() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    expected_window = int(now[0] // 60)
    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.4",
    )

    for idx in range(API_RATE_LIMIT_PER_MIN):
        resp = client.get(
            f"{API_PREFIX}/stocks",
            headers={
                "X-API-Key": f"spoofed-key-{idx}",
                "X-Forwarded-For": f"198.51.100.{idx + 1}",
            },
        )
        assert resp.status_code == 200

    # 101st request with yet another arbitrary X-API-Key / X-Forwarded-For still hits 429
    blocked = client.get(
        f"{API_PREFIX}/stocks",
        headers={
            "X-API-Key": "spoofed-key-bypass",
            "X-Forwarded-For": "203.0.113.99",
        },
    )
    assert blocked.status_code == 429
    assert fake_redis.keys("rl:*") == [f"rl:10.0.0.4:{expected_window}"]


def test_rate_limit_allowlisted_keys_isolate_clients_and_hash_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    expected_window = int(now[0] // 60)
    key_alpha = "secret-alpha-key"
    key_beta = "secret-beta-key"
    monkeypatch.setattr(settings, "API_KEYS", frozenset({key_alpha, key_beta}))

    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.5",
    )

    # Exhaust allowlisted key_alpha
    for _ in range(API_RATE_LIMIT_PER_MIN):
        assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": key_alpha}).status_code == 200
    assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": key_alpha}).status_code == 429

    # Different allowlisted key_beta from the same peer IP has its own bucket
    resp_beta = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": key_beta})
    assert resp_beta.status_code == 200
    assert resp_beta.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)

    # Unrecognized key falls back to peer IP bucket and shares it with keyless requests
    resp_invalid = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "not-allowlisted"})
    assert resp_invalid.status_code == 200
    assert resp_invalid.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)

    resp_no_key = client.get(f"{API_PREFIX}/stocks")
    assert resp_no_key.status_code == 200
    assert resp_no_key.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 2)

    alpha_hash = hashlib.sha256(key_alpha.encode("utf-8")).hexdigest()
    beta_hash = hashlib.sha256(key_beta.encode("utf-8")).hexdigest()
    stored_keys = set(fake_redis.keys("rl:*"))
    assert stored_keys == {
        f"rl:key:{alpha_hash}:{expected_window}",
        f"rl:key:{beta_hash}:{expected_window}",
        f"rl:10.0.0.5:{expected_window}",
    }
    for k in stored_keys:
        assert key_alpha not in k
        assert key_beta not in k
        assert "not-allowlisted" not in k


def test_rate_limit_fails_open_when_redis_raises(caplog: pytest.LogCaptureFixture) -> None:
    class _BrokenRedis:
        def incr(self, _key: str) -> int:
            raise redis.ConnectionError("Redis container stopped")

    now = [1_700_000_010.0]
    client = _build_client(redis_client_factory=_BrokenRedis, clock=lambda: now[0])

    with caplog.at_level(logging.WARNING, logger="src.api.rate_limit"):
        resp = client.get(f"{API_PREFIX}/stocks")

    assert resp.status_code == 200
    assert resp.headers["X-RateLimit-Limit"] == str(API_RATE_LIMIT_PER_MIN)
    assert resp.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN)
    assert "X-RateLimit-Reset" in resp.headers
    assert any("failing open" in rec.message.lower() for rec in caplog.records)
