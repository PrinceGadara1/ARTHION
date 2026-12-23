"""
src/api/rate_limit.py

Redis-backed fixed-window (60s) rate limiter middleware.
Uses ``INCR`` + ``EXPIRE`` on key ``rl:{client}:{window}`` and fails open
with a warning log if Redis is unreachable.
"""

from __future__ import annotations

import ipaddress
import secrets
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from config import settings
from config.settings import API_PREFIX, API_RATE_LIMIT_PER_MIN
from src.database import redis_cache
from src.utils.logger import get_logger

logger = get_logger(__name__)

WINDOW_SECONDS = 60
DAILY_QUOTA_TTL_SECONDS = 48 * 3600
IST = ZoneInfo("Asia/Kolkata")
INTERNAL_API_KEY_HEADER = "X-Internal-API-Key"
CLIENT_IP_HEADER = "X-Client-IP"

TIER_LIMITS: dict[str, int] = {
    "free": API_RATE_LIMIT_PER_MIN,
    "premium": API_RATE_LIMIT_PER_MIN,
}


def _extract_trusted_client_ip(request: Request) -> str | None:
    """
    Return the validated client IP from ``X-Client-IP`` only when the caller
    presents a matching ``X-Internal-API-Key`` header (constant-time check).
    """
    expected_key = settings.INTERNAL_API_KEY
    if not expected_key:
        return None
    provided_key = request.headers.get(INTERNAL_API_KEY_HEADER, "")
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        return None
    raw_ip = request.headers.get(CLIENT_IP_HEADER, "").strip()
    if not raw_ip:
        return None
    candidate = raw_ip.split(",")[-1].strip()
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def get_client_identifier(request: Request) -> str:
    """
    Identify anonymous callers by trusted proxy ``X-Client-IP`` (only if
    ``X-Internal-API-Key`` matches) or fall back to the direct connection peer IP.
    """
    trusted_ip = _extract_trusted_client_ip(request)
    if trusted_ip is not None:
        return trusted_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def get_rate_limit_for_tier(tier: str = "free") -> int:
    """Return configured requests-per-minute limit for ``tier``."""
    return TIER_LIMITS.get(tier, TIER_LIMITS["free"])


def check_daily_quota(
    redis_client: Any,
    user_id: int | str,
    tier: str,
    now: float,
) -> tuple[bool, int | None, int, int]:
    """
    Enforce the IST daily quota for ``free`` users via Redis ``INCR`` + ``EXPIRE 48h``
    on ``quota:{user_id}:{YYYYMMDD}``. Premium users bypass the counter entirely.
    Returns ``(allowed, remaining, reset_at, retry_after)``.
    """
    dt_ist = datetime.fromtimestamp(float(now), tz=IST)
    next_midnight_ist = datetime(
        dt_ist.year, dt_ist.month, dt_ist.day, tzinfo=IST
    ) + timedelta(days=1)
    reset_at = int(next_midnight_ist.timestamp())
    retry_after = max(1, int(reset_at - int(now)))

    if tier == "premium":
        return True, None, reset_at, 0

    limit = settings.FREE_DAILY_LIMIT
    day_str = dt_ist.strftime("%Y%m%d")
    key = f"quota:{user_id}:{day_str}"
    count = int(redis_client.incr(key))
    if count == 1:
        redis_client.expire(key, DAILY_QUOTA_TTL_SECONDS)
    remaining = max(0, limit - count)
    return count <= limit, remaining, reset_at, retry_after


def check_rate_limit(
    redis_client: Any,
    *,
    namespace: str,
    client_id: str,
    limit: int,
    window_seconds: int,
    now: float,
) -> tuple[bool, int, int, int]:
    """
    Increment a fixed-window Redis counter and return
    ``(allowed, remaining, reset_at, retry_after)``.
    """
    window = int(now // window_seconds)
    reset_at = (window + 1) * window_seconds
    retry_after = max(1, int(reset_at - int(now)))
    key = f"{namespace}:{client_id}:{window}"
    count = int(redis_client.incr(key))
    if count == 1:
        redis_client.expire(key, window_seconds)
    remaining = max(0, limit - count)
    return count <= limit, remaining, reset_at, retry_after


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Fixed-window (60s) Redis rate-limiting middleware with fail-open semantics."""

    def __init__(
        self,
        app: Any,
        *,
        redis_client_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] | None = None,
        exempt_paths: frozenset[str] | None = None,
    ) -> None:
        super().__init__(app)
        self._redis_factory = redis_client_factory
        self._clock = clock or time.time
        self._exempt_paths = exempt_paths or frozenset({f"{API_PREFIX}/health", "/health"})

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        if request.url.path in self._exempt_paths:
            return await call_next(request)

        now = float(self._clock())
        window = int(now // WINDOW_SECONDS)
        reset_at = (window + 1) * WINDOW_SECONDS
        retry_after = max(1, int(reset_at - int(now)))
        limit = get_rate_limit_for_tier("free")
        client_id = get_client_identifier(request)
        key = f"rl:{client_id}:{window}"

        remaining = limit
        over_limit = False

        try:
            client = (self._redis_factory or redis_cache.get_client)()
            allowed, remaining, reset_at, retry_after = check_rate_limit(
                client,
                namespace="rl",
                client_id=client_id,
                limit=limit,
                window_seconds=WINDOW_SECONDS,
                now=now,
            )
            over_limit = not allowed
        except Exception as exc:
            logger.warning("Rate limiter Redis error for %s (failing open): %s", key, exc)

        rate_headers = {
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": str(remaining),
            "X-RateLimit-Reset": str(reset_at),
        }

        if over_limit:
            rate_headers["Retry-After"] = str(retry_after)
            return JSONResponse(
                status_code=429,
                content={"error": "Rate limit exceeded", "code": 429},
                headers=rate_headers,
            )

        response = await call_next(request)
        for header_name, header_val in rate_headers.items():
            response.headers[header_name] = header_val
        return response
