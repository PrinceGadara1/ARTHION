"""
src/api/deps.py

FastAPI dependencies for per-request DataStore lifecycle and symbol validation.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
import time
from typing import Any

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import settings
from src.api.errors import StockNotFound
from src.api.rate_limit import check_daily_quota
from src.api.schemas import VALID_SYMBOLS, normalize_symbol
from src.auth.tokens import TokenError, decode_token
from src.database import redis_cache
from src.database.data_store import DataStore

bearer_scheme = HTTPBearer(auto_error=False)
_BEARER_HEADERS = {"WWW-Authenticate": "Bearer"}


def get_store() -> Generator[DataStore, None, None]:
    """Yield a DataStore facade backed by the process-wide singleton engine."""
    # Do not call store.close() per request: DataStore wraps the shared singleton
    # SQLAlchemy engine, and individual connections return to the pool automatically
    # when each `with self._engine.connect()` block exits.
    yield DataStore()


def get_redis_client(request: Request) -> Any:
    """Return the configured Redis client (or app-level factory override for tests)."""
    factory: Callable[[], Any] | None = getattr(request.app.state, "redis_client_factory", None)
    return (factory or redis_cache.get_client)()


def get_clock(request: Request) -> Callable[[], float]:
    """Return the wall-clock function (injectable in tests via ``create_app``)."""
    clock: Callable[[], float] | None = getattr(request.app.state, "rate_limit_clock", None)
    return clock or time.time


def get_valid_symbol(symbol: str) -> str:
    """Normalize ``symbol`` (uppercase, strip ``.NS``) and verify NIFTY 50 membership."""
    cleaned = normalize_symbol(symbol)
    if not cleaned or cleaned not in VALID_SYMBOLS:
        raise StockNotFound(cleaned or symbol)
    return cleaned


def _unauthorized(detail: str = "Invalid or expired token") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers=_BEARER_HEADERS)


def get_optional_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> dict[str, Any] | None:
    """
    Return the authenticated user dict if a valid Bearer access token is present,
    ``None`` if no Authorization header was sent, or raise 401 if the header is
    malformed, the token is invalid/expired/revoked, or the user is missing/inactive.
    Tier is always read from the DB row, never trusted from the token claim alone.
    """
    auth_header = request.headers.get("authorization")
    if auth_header is None:
        return None
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise _unauthorized("Invalid authorization header")

    try:
        claims = decode_token(
            credentials.credentials,
            "access",
            redis_client=redis_client,
            clock=clock,
        )
    except TokenError as exc:
        raise _unauthorized(f"Token {exc.reason}") from exc

    try:
        user_id = int(claims["sub"])
    except (TypeError, ValueError) as exc:
        raise _unauthorized("Invalid token subject") from exc

    user = store.get_user_by_id(user_id)
    if user is None or not user.get("is_active", False):
        raise _unauthorized("User inactive or not found")

    return {
        "id": user["id"],
        "email": user["email"],
        "tier": user["tier"],
        "is_active": user["is_active"],
        "jti": claims["jti"],
        "exp": claims["exp"],
    }


def require_user(
    user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Require an authenticated active user; raise 401 with Bearer challenge if missing."""
    if user is None:
        raise _unauthorized("Not authenticated")
    return user


def require_premium(
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    """Require an authenticated user whose DB-backed tier is ``premium``."""
    if user.get("tier") != "premium":
        raise HTTPException(status_code=403, detail="Premium subscription required")
    return user


def require_user_metered(
    response: Response,
    user: dict[str, Any] = Depends(require_user),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> dict[str, Any]:
    """Require an authenticated user and enforce the IST daily quota for free tier."""
    tier = user.get("tier", "free")
    allowed, remaining, reset_at, retry_after = check_daily_quota(
        redis_client,
        user["id"],
        tier,
        float(clock()),
    )
    if tier != "premium":
        limit = settings.FREE_DAILY_LIMIT
        daily_headers = {
            "X-RateLimit-Daily-Limit": str(limit),
            "X-RateLimit-Daily-Remaining": str(remaining if remaining is not None else 0),
            "X-RateLimit-Daily-Reset": str(reset_at),
        }
        if not allowed:
            daily_headers["Retry-After"] = str(retry_after)
            raise HTTPException(
                status_code=429,
                detail="Daily limit reached",
                headers=daily_headers,
            )
        for header_name, header_val in daily_headers.items():
            response.headers[header_name] = header_val
    return user
