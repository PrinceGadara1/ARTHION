"""
tests/test_api_rate_limit.py

Rate limiter tests using fakeredis: 100 ok + 101st 429, client isolation,
clock-injected 60s window rollover (no sleep), /health exemption, and
fail-open with warning log when Redis raises.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import fakeredis
import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

from config import settings
from config.settings import API_PREFIX, API_RATE_LIMIT_PER_MIN, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app
from src.auth.tokens import create_access_token

IST = ZoneInfo("Asia/Kolkata")
_TEST_SECRET = "q" * 48


class _DummyStore:
    def __init__(self, users: dict[int, dict] | None = None, signals: dict[str, pd.DataFrame] | None = None) -> None:
        self._users = users or {}
        self._signals = signals or {}

    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        return self._signals.get(str(symbol or "").upper(), pd.DataFrame())

    def get_user_by_id(self, user_id: int) -> dict | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def check_connection(self) -> dict:
        return {
            "postgres": {"server_version": "PostgreSQL 16.4"},
            "mongodb": {"status": "connected"},
            "redis": {"status": "connected"},
        }

    def close(self) -> None:
        pass


def _make_user_header(
    store: _DummyStore,
    user_id: int,
    tier: str,
    *,
    clock=None,
) -> dict[str, str]:
    store._users[user_id] = {
        "id": user_id,
        "email": f"user{user_id}@example.com",
        "tier": tier,
        "is_active": True,
    }
    token, _, _ = create_access_token(user_id, tier, clock=clock)
    return {"Authorization": f"Bearer {token}"}


def _tcs_signal_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "TCS",
                "trade_date": datetime.now(IST).date(),
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "BUY",
                "confidence": Decimal("0.74"),
                "p_buy": Decimal("0.74"),
                "p_hold": Decimal("0.18"),
                "p_sell": Decimal("0.08"),
                "risk_score": Decimal("35.0"),
                "risk_rating": "Medium",
                "drivers": [],
                "explanation": "Steady.",
                "model_version": "v1",
            }
        ]
    )


def _build_client(
    *,
    redis_client_factory,
    clock,
    client_host: str = "10.0.0.1",
    store: _DummyStore | None = None,
) -> TestClient:
    app = create_app(redis_client_factory=redis_client_factory, rate_limit_clock=clock)
    active_store = store or _DummyStore()

    def _override() -> Generator[_DummyStore, None, None]:
        yield active_store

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


def test_rate_limit_ignores_all_x_api_keys_even_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    expected_window = int(now[0] // 60)
    monkeypatch.setattr(settings, "API_KEYS", frozenset({"secret-alpha-key", "secret-beta-key"}))

    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        client_host="10.0.0.5",
    )

    for idx in range(API_RATE_LIMIT_PER_MIN):
        key = "secret-alpha-key" if idx % 2 == 0 else f"rotated-{idx}"
        assert client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": key}).status_code == 200

    blocked = client.get(f"{API_PREFIX}/stocks", headers={"X-API-Key": "secret-beta-key"})
    assert blocked.status_code == 429
    assert fake_redis.keys("rl:*") == [f"rl:10.0.0.5:{expected_window}"]


def test_signal_anonymous_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(redis_client_factory=lambda: fake_redis, clock=lambda: now[0])

    resp = client.get(f"{API_PREFIX}/stocks/TCS/signal")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_daily_quota_free_blocks_51st_and_premium_unlimited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "FREE_DAILY_LIMIT", 50)
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [datetime(2026, 12, 19, 12, 0, tzinfo=IST).timestamp()]
    store = _DummyStore(signals={"TCS": _tcs_signal_df()})
    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        store=store,
    )

    free_hdr = _make_user_header(store, 1, "free", clock=lambda: now[0])
    for idx in range(1, 51):
        resp = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr)
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Daily-Limit"] == "50"
        assert resp.headers["X-RateLimit-Daily-Remaining"] == str(50 - idx)

    over = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr)
    assert over.status_code == 429
    assert over.json() == {"error": "Daily limit reached", "code": 429}
    assert over.headers["X-RateLimit-Daily-Limit"] == "50"
    assert over.headers["X-RateLimit-Daily-Remaining"] == "0"
    next_midnight = datetime(2026, 12, 20, 0, 0, tzinfo=IST)
    expected_reset = int(next_midnight.timestamp())
    assert over.headers["X-RateLimit-Daily-Reset"] == str(expected_reset)
    assert int(over.headers["Retry-After"]) == expected_reset - int(now[0])
    assert 0 < fake_redis.ttl("quota:1:20261219") <= 48 * 3600

    # Premium user is never blocked and does not increment a quota key
    prem_hdr = _make_user_header(store, 2, "premium", clock=lambda: now[0])
    now[0] += 60.0  # move to fresh per-minute IP window
    for _ in range(60):
        resp = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=prem_hdr)
        assert resp.status_code == 200
        assert "X-RateLimit-Daily-Limit" not in resp.headers
    assert fake_redis.keys("quota:2:*") == []

    # After IST midnight rollover, free user is allowed again
    now[0] = (next_midnight + timedelta(minutes=1)).timestamp()
    free_hdr_next_day = _make_user_header(store, 1, "free", clock=lambda: now[0])
    reset_resp = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr_next_day)
    assert reset_resp.status_code == 200
    assert reset_resp.headers["X-RateLimit-Daily-Remaining"] == "49"


def test_daily_quota_respects_free_daily_limit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "FREE_DAILY_LIMIT", 2)
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [datetime(2026, 12, 19, 12, 0, tzinfo=IST).timestamp()]
    store = _DummyStore(signals={"TCS": _tcs_signal_df()})
    client = _build_client(
        redis_client_factory=lambda: fake_redis,
        clock=lambda: now[0],
        store=store,
    )
    free_hdr = _make_user_header(store, 10, "free", clock=lambda: now[0])

    assert client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr).status_code == 200
    assert client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr).status_code == 200
    third = client.get(f"{API_PREFIX}/stocks/TCS/signal", headers=free_hdr)
    assert third.status_code == 429
    assert int(third.headers["Retry-After"]) >= 1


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
