"""
tests/test_api_rate_limit.py

Rate limiter tests using fakeredis: 100 ok + 101st 429, client isolation,
clock-injected 60s window rollover (no sleep), /health exemption, and
fail-open with warning log when Redis raises.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

import fakeredis
import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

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
) -> TestClient:
    app = create_app(redis_client_factory=redis_client_factory, rate_limit_clock=clock)

    def _override() -> Generator[_DummyStore, None, None]:
        yield _DummyStore()

    app.dependency_overrides[get_store] = _override
    return TestClient(app)


def test_rate_limit_100_ok_101st_429_and_headers() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]  # window = 28333333, reset = 28333334 * 60 = 1700000040
    client = _build_client(redis_client_factory=lambda: fake_redis, clock=lambda: now[0])

    limit = API_RATE_LIMIT_PER_MIN
    expected_window = int(now[0] // 60)
    expected_reset = str((expected_window + 1) * 60)

    for idx in range(1, limit + 1):
        resp = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "client-a"})
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == str(limit)
        assert resp.headers["X-RateLimit-Remaining"] == str(limit - idx)
        assert resp.headers["X-RateLimit-Reset"] == expected_reset

    # 101st request is rejected with 429 + Retry-After
    over = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "client-a"})
    assert over.status_code == 429
    assert over.json() == {"error": "Rate limit exceeded", "code": 429}
    assert over.headers["X-RateLimit-Limit"] == str(limit)
    assert over.headers["X-RateLimit-Remaining"] == "0"
    assert over.headers["X-RateLimit-Reset"] == expected_reset
    assert int(over.headers["Retry-After"]) >= 1

    # Verify Redis key format and TTL
    redis_key = f"rl:client-a:{expected_window}"
    assert int(fake_redis.get(redis_key)) == limit + 1
    assert 0 < fake_redis.ttl(redis_key) <= 60


def test_rate_limit_isolates_clients_and_exempts_health() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(redis_client_factory=lambda: fake_redis, clock=lambda: now[0])

    # Exhaust client-a
    for _ in range(API_RATE_LIMIT_PER_MIN):
        assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "client-a"}).status_code == 200
    assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "client-a"}).status_code == 429

    # Different API-Key client is unaffected
    other = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "client-b"})
    assert other.status_code == 200
    assert other.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)

    # Fallback IP client (no X-API-Key) is also unaffected
    ip_client = client.get(f"{API_PREFIX}/stocks")
    assert ip_client.status_code == 200
    assert ip_client.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)

    # /health is exempt even for the rate-limited client
    health_resp = client.get(f"{API_PREFIX}/health", headers={"X-API-Key": "client-a"})
    assert health_resp.status_code == 200
    assert "X-RateLimit-Limit" not in health_resp.headers


def test_rate_limit_window_rollover_with_injected_clock() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(redis_client_factory=lambda: fake_redis, clock=lambda: now[0])

    for _ in range(API_RATE_LIMIT_PER_MIN):
        assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "rollover"}).status_code == 200
    assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "rollover"}).status_code == 429

    # Advance clock into next 60s window (no sleep)
    now[0] += 60.0
    after_rollover = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "rollover"})
    assert after_rollover.status_code == 200
    assert after_rollover.headers["X-RateLimit-Remaining"] == str(API_RATE_LIMIT_PER_MIN - 1)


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
