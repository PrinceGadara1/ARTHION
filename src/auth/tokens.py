"""
src/auth/tokens.py

JWT access/refresh tokens with Redis-backed blacklist and single-use rotation (Step 3.2).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
import uuid

import jwt

from config import settings
from src.database import redis_cache
from src.utils.logger import get_logger

logger = get_logger(__name__)

Clock = Callable[[], datetime | float | int]
_REQUIRED_CLAIMS = ("exp", "iat", "sub", "jti", "type")
_BLACKLIST_PREFIX = "bl:"
_REFRESH_PREFIX = "refresh:"


class TokenError(Exception):
    """Raised when a token fails signature, expiry, claim, type, or revocation checks."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = reason
        super().__init__(message or reason)


def _get_redis(redis_client: Any | None) -> Any:
    return redis_client if redis_client is not None else redis_cache.get_client()


def _to_ts(value: datetime | float | int) -> int:
    if isinstance(value, bool):
        raise ValueError("timestamp cannot be a bool")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    return int(value)


def _now_ts(clock: Clock | None) -> int:
    if clock is None:
        return int(datetime.now(timezone.utc).timestamp())
    return _to_ts(clock())


def create_access_token(
    user_id: int | str,
    tier: str,
    *,
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> tuple[str, str, int]:
    """Create a signed short-lived access JWT. Returns ``(token, jti, exp)``."""
    del redis_client  # accepted for consistent injectable signature
    secret = settings.require_jwt_secret()
    iat = _now_ts(clock)
    exp = iat + settings.ACCESS_TOKEN_MINUTES * 60
    jti = str(uuid.uuid4())
    payload = {
        "sub": str(user_id),
        "tier": tier,
        "type": "access",
        "jti": jti,
        "iat": iat,
        "exp": exp,
    }
    token = jwt.encode(payload, secret, algorithm=settings.JWT_ALGORITHM)
    return token, jti, exp


def create_refresh_token(
    user_id: int | str,
    *,
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> tuple[str, str, int]:
    """
    Create a signed refresh JWT and persist ``refresh:{jti}`` in Redis.
    Fails closed if Redis is unreachable. Returns ``(token, jti, exp)``.
    """
    secret = settings.require_jwt_secret()
    ttl = settings.REFRESH_TOKEN_DAYS * 86400
    iat = _now_ts(clock)
    exp = iat + ttl
    jti = str(uuid.uuid4())
    sub = str(user_id)
    payload = {
        "sub": sub,
        "type": "refresh",
        "jti": jti,
        "iat": iat,
        "exp": exp,
    }
    token = jwt.encode(payload, secret, algorithm=settings.JWT_ALGORITHM)
    client = _get_redis(redis_client)
    client.set(f"{_REFRESH_PREFIX}{jti}", sub, ex=ttl)
    return token, jti, exp


def revoke_access(
    jti: str,
    exp: datetime | float | int,
    *,
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> bool:
    """Blacklist an access token jti in Redis until its expiration."""
    remaining = _to_ts(exp) - _now_ts(clock)
    if remaining <= 0:
        return False
    client = _get_redis(redis_client)
    client.set(f"{_BLACKLIST_PREFIX}{jti}", "1", ex=remaining)
    return True


def is_revoked(
    jti: str,
    *,
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> bool:
    """Return True if an access token jti is blacklisted in Redis. Fails closed on error."""
    del clock  # accepted for consistent injectable signature
    client = _get_redis(redis_client)
    return bool(client.exists(f"{_BLACKLIST_PREFIX}{jti}"))


def decode_token(
    token: str,
    expected_type: str,
    *,
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """
    Decode and validate a JWT for ``expected_type`` (``"access"`` or ``"refresh"``).
    Always pins ``algorithms=[settings.JWT_ALGORITHM]``, checks required claims,
    rejects wrong token type, and checks the Redis blacklist for access tokens.
    """
    if not isinstance(token, str) or not token:
        raise TokenError("invalid")

    secret = settings.require_jwt_secret()
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[settings.JWT_ALGORITHM],
            options={
                "require": list(_REQUIRED_CLAIMS),
                "verify_exp": clock is None,
                "verify_iat": clock is None,
            },
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenError("expired") from exc
    except jwt.PyJWTError as exc:
        raise TokenError("invalid") from exc

    exp = claims.get("exp")
    iat = claims.get("iat")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise TokenError("invalid")
    if isinstance(iat, bool) or not isinstance(iat, (int, float)):
        raise TokenError("invalid")
    if clock is not None and exp <= _now_ts(clock):
        raise TokenError("expired")

    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        raise TokenError("invalid")
    if not isinstance(claims.get("jti"), str) or not claims["jti"]:
        raise TokenError("invalid")
    if claims.get("type") != expected_type:
        raise TokenError("wrong_type")

    if expected_type == "access" and is_revoked(
        claims["jti"], redis_client=redis_client, clock=clock
    ):
        raise TokenError("revoked")

    return claims


def rotate_refresh(
    refresh_token: str,
    *,
    tier: str = "free",
    redis_client: Any | None = None,
    clock: Clock | None = None,
) -> tuple[str, str]:
    """
    Atomically consume a single-use refresh token via GETDEL and issue a new
    ``(access_token, refresh_token)`` pair. Raises ``TokenError("revoked")`` on
    reuse and fails closed if Redis is unreachable.
    """
    claims = decode_token(
        refresh_token,
        "refresh",
        redis_client=redis_client,
        clock=clock,
    )
    client = _get_redis(redis_client)
    stored_sub = client.getdel(f"{_REFRESH_PREFIX}{claims['jti']}")
    if isinstance(stored_sub, bytes):
        stored_sub = stored_sub.decode("utf-8")
    if stored_sub is None or stored_sub != claims["sub"]:
        logger.warning("refresh token reuse or missing key for jti=%s", claims["jti"])
        raise TokenError("revoked")

    new_access, _, _ = create_access_token(
        claims["sub"], tier, redis_client=client, clock=clock
    )
    new_refresh, _, _ = create_refresh_token(
        claims["sub"], redis_client=client, clock=clock
    )
    return new_access, new_refresh
