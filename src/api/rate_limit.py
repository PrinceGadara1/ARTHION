"""
src/api/rate_limit.py

Redis-backed fixed-window (60s) rate limiter middleware.
Uses ``INCR`` + ``EXPIRE`` on key ``rl:{client}:{window}`` and fails open
with a warning log if Redis is unreachable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections.abc import Callable
from typing import Any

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

# Step 3.2 will add authenticated tiers (e.g. pro/admin) alongside "free".
TIER_LIMITS: dict[str, int] = {
    "free": API_RATE_LIMIT_PER_MIN,
}


def _get_allowed_api_keys() -> tuple[str, ...]:
    configured = getattr(settings, "API_KEYS", None)
    if configured:
        if isinstance(configured, str):
            return tuple(k.strip() for k in configured.split(",") if k.strip())
        return tuple(str(k).strip() for k in configured if str(k).strip())
    env_val = os.getenv("API_KEYS", "").strip()
    if env_val:
        return tuple(k.strip() for k in env_val.split(",") if k.strip())
    return ()


def get_client_identifier(request: Request) -> str:
    """
    Identify caller by validated, SHA-256 hashed ``X-API-Key`` when present in
    configured ``API_KEYS``; otherwise fall back to the connection peer IP.
    """
    api_key = request.headers.get("X-API-Key")
    if api_key and api_key.strip():
        candidate = api_key.strip()
        candidate_bytes = candidate.encode("utf-8")
        matched: str | None = None
        for allowed in _get_allowed_api_keys():
            if hmac.compare_digest(candidate_bytes, allowed.encode("utf-8")):
                matched = allowed
        if matched is not None:
            digest = hashlib.sha256(matched.encode("utf-8")).hexdigest()
            return f"key:{digest}"

    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def get_rate_limit_for_tier(tier: str = "free") -> int:
    """Return configured requests-per-minute limit for ``tier``."""
    return TIER_LIMITS.get(tier, TIER_LIMITS["free"])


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
