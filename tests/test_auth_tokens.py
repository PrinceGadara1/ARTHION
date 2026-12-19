"""
tests/test_auth_tokens.py

Offline unit tests for JWT creation, validation, blacklist, and rotation (Step 3.2-S1).
"""

from __future__ import annotations

import base64
import json

import fakeredis
import pytest
import redis

from config import settings
from src.auth.tokens import (
    TokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    is_revoked,
    revoke_access,
    rotate_refresh,
)

_TEST_SECRET = "t" * 48


class _FakeClock:
    def __init__(self, start: int = 1_700_000_000) -> None:
        self.now = start

    def __call__(self) -> int:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += seconds


@pytest.fixture(autouse=True)
def _jwt_secret(monkeypatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "ACCESS_TOKEN_MINUTES", 15)
    monkeypatch.setattr(settings, "REFRESH_TOKEN_DAYS", 7)


@pytest.fixture
def fake_redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def clock():
    return _FakeClock()


def _b64url(data: dict) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def test_access_and_refresh_roundtrip(fake_redis, clock):
    access, a_jti, a_exp = create_access_token(42, "premium", redis_client=fake_redis, clock=clock)
    a_claims = decode_token(access, "access", redis_client=fake_redis, clock=clock)
    assert a_claims["sub"] == "42"
    assert a_claims["tier"] == "premium"
    assert a_claims["type"] == "access"
    assert a_claims["jti"] == a_jti
    assert a_claims["iat"] == clock.now
    assert a_claims["exp"] == a_exp == clock.now + 15 * 60

    refresh, r_jti, r_exp = create_refresh_token(42, redis_client=fake_redis, clock=clock)
    assert fake_redis.get(f"refresh:{r_jti}") == "42"
    assert 0 < fake_redis.ttl(f"refresh:{r_jti}") <= 7 * 86400
    r_claims = decode_token(refresh, "refresh", redis_client=fake_redis, clock=clock)
    assert r_claims["sub"] == "42"
    assert r_claims["type"] == "refresh"
    assert r_claims["jti"] == r_jti
    assert r_claims["exp"] == r_exp == clock.now + 7 * 86400


def test_expired_token_rejected(fake_redis, clock):
    access, _, _ = create_access_token(1, "free", redis_client=fake_redis, clock=clock)
    refresh, _, _ = create_refresh_token(1, redis_client=fake_redis, clock=clock)

    clock.advance(15 * 60)
    with pytest.raises(TokenError) as exc_info:
        decode_token(access, "access", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "expired"

    # Refresh token still valid at +15m, expired at +7d
    decode_token(refresh, "refresh", redis_client=fake_redis, clock=clock)
    clock.advance(7 * 86400)
    with pytest.raises(TokenError) as exc_info:
        decode_token(refresh, "refresh", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "expired"


def test_tampered_signature_rejected(fake_redis, clock):
    token, _, _ = create_access_token(1, "free", redis_client=fake_redis, clock=clock)
    header, payload, sig = token.split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    tampered = f"{header}.{payload}.{flipped}"
    with pytest.raises(TokenError) as exc_info:
        decode_token(tampered, "access", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "invalid"


def test_alg_none_token_rejected(fake_redis, clock):
    header = _b64url({"alg": "none", "typ": "JWT"})
    payload = _b64url(
        {
            "sub": "1",
            "tier": "premium",
            "type": "access",
            "jti": "forged-jti",
            "iat": clock.now,
            "exp": clock.now + 900,
        }
    )
    forged = f"{header}.{payload}."
    with pytest.raises(TokenError) as exc_info:
        decode_token(forged, "access", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "invalid"


def test_refresh_rotation_single_use(fake_redis, clock):
    refresh, old_jti, _ = create_refresh_token(7, redis_client=fake_redis, clock=clock)
    new_access, new_refresh = rotate_refresh(
        refresh, tier="premium", redis_client=fake_redis, clock=clock
    )
    assert fake_redis.get(f"refresh:{old_jti}") is None

    a_claims = decode_token(new_access, "access", redis_client=fake_redis, clock=clock)
    assert a_claims["sub"] == "7"
    assert a_claims["tier"] == "premium"

    r_claims = decode_token(new_refresh, "refresh", redis_client=fake_redis, clock=clock)
    assert r_claims["jti"] != old_jti
    assert fake_redis.get(f"refresh:{r_claims['jti']}") == "7"

    with pytest.raises(TokenError) as exc_info:
        rotate_refresh(refresh, redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "revoked"


def test_access_token_passed_to_refresh_path_wrong_type(fake_redis, clock):
    access, _, _ = create_access_token(1, "free", redis_client=fake_redis, clock=clock)
    with pytest.raises(TokenError) as exc_info:
        decode_token(access, "refresh", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "wrong_type"

    with pytest.raises(TokenError) as exc_info:
        rotate_refresh(access, redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "wrong_type"


def test_blacklisted_access_token_revoked(fake_redis, clock):
    access, jti, exp = create_access_token(9, "free", redis_client=fake_redis, clock=clock)
    assert is_revoked(jti, redis_client=fake_redis, clock=clock) is False

    clock.advance(120)
    assert revoke_access(jti, exp, redis_client=fake_redis, clock=clock) is True
    assert is_revoked(jti, redis_client=fake_redis, clock=clock) is True
    assert fake_redis.ttl(f"bl:{jti}") == 15 * 60 - 120

    with pytest.raises(TokenError) as exc_info:
        decode_token(access, "access", redis_client=fake_redis, clock=clock)
    assert exc_info.value.reason == "revoked"


def test_redis_unreachable_fails_closed(clock):
    class _BrokenRedis:
        def set(self, *args, **kwargs):
            raise redis.ConnectionError("redis down")

        def exists(self, *args, **kwargs):
            raise redis.ConnectionError("redis down")

        def getdel(self, *args, **kwargs):
            raise redis.ConnectionError("redis down")

    broken = _BrokenRedis()
    with pytest.raises(redis.ConnectionError):
        create_refresh_token(1, redis_client=broken, clock=clock)

    access, _, _ = create_access_token(1, "free", redis_client=broken, clock=clock)
    with pytest.raises(redis.ConnectionError):
        decode_token(access, "access", redis_client=broken, clock=clock)

    good_redis = fakeredis.FakeRedis(decode_responses=True)
    refresh, _, _ = create_refresh_token(1, redis_client=good_redis, clock=clock)
    with pytest.raises(redis.ConnectionError):
        rotate_refresh(refresh, redis_client=broken, clock=clock)
