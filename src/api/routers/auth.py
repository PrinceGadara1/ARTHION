"""
src/api/routers/auth.py

Authentication endpoints: register, login, refresh rotation, logout, and me (Step 3.2).
All routes using DataStore/Redis stay sync ``def`` so FastAPI runs them in the threadpool.
"""

from __future__ import annotations

from collections.abc import Callable
import re
import secrets
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from config import settings
from src.api.deps import get_clock, get_redis_client, get_store, require_user
from src.api.rate_limit import WINDOW_SECONDS, check_rate_limit, get_client_identifier
from src.api.schemas import ERROR_RESPONSES
from src.auth.passwords import MAX_PASSWORD_BYTES, hash_password, verify_password
from src.auth.tokens import (
    TokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    revoke_access,
    rotate_refresh,
)
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_BEARER_HEADERS = {"WWW-Authenticate": "Bearer"}
_dummy_password_hash: str | None = None


def _get_dummy_hash() -> str:
    """Lazily compute a dummy bcrypt hash used to equalize unknown-email login timing."""
    global _dummy_password_hash
    if _dummy_password_hash is None:
        _dummy_password_hash = hash_password("dummy-timing-equalizer-password")
    return _dummy_password_hash


def _invalid_credentials() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Invalid credentials",
        headers=_BEARER_HEADERS,
    )


def _enforce_auth_rate_limit(
    *,
    request: Request,
    redis_client: Any,
    clock: Callable[[], float],
    action: str,
    limit: int,
) -> None:
    """Enforce a stricter per-IP fixed-window limit on auth endpoints (fail-open on Redis error)."""
    client_id = get_client_identifier(request)
    try:
        allowed, remaining, reset_at, retry_after = check_rate_limit(
            redis_client,
            namespace=f"rl:auth:{action}",
            client_id=client_id,
            limit=limit,
            window_seconds=WINDOW_SECONDS,
            now=float(clock()),
        )
    except Exception as exc:
        logger.warning("Auth rate limiter Redis error for %s/%s (failing open): %s", action, client_id, exc)
        return

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many {action} attempts. Please try again later.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": str(remaining),
                "X-RateLimit-Reset": str(reset_at),
            },
        )


def _normalize_and_validate_email(value: str) -> str:
    cleaned = value.strip().lower()
    if not _EMAIL_RE.match(cleaned):
        raise ValueError("Invalid email address")
    return cleaned


class RegisterRequest(BaseModel):
    """Request body for ``POST /api/v1/auth/register``."""

    email: str
    password: str = Field(min_length=8, max_length=72)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return _normalize_and_validate_email(value)

    @field_validator("password")
    @classmethod
    def _validate_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise ValueError(f"password must be at most {MAX_PASSWORD_BYTES} UTF-8 bytes")
        return value


class LoginRequest(BaseModel):
    """Request body for ``POST /api/v1/auth/login``."""

    email: str
    password: str = Field(min_length=1)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        return _normalize_and_validate_email(value)


class RefreshRequest(BaseModel):
    """Request body for ``POST /api/v1/auth/refresh``."""

    refresh_token: str = Field(min_length=1)


class LogoutRequest(BaseModel):
    """Optional request body for ``POST /api/v1/auth/logout``."""

    refresh_token: str | None = None


class UserResponse(BaseModel):
    """Public user profile returned by register and me endpoints."""

    id: int
    email: str
    tier: str


class TokenResponse(BaseModel):
    """Access + refresh JWT pair returned by login and refresh endpoints."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class WsTicketResponse(BaseModel):
    """Short-lived single-use ticket for WebSocket authentication."""

    ticket: str
    expires_in: int


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=201,
    summary="Register a new user account",
    responses=ERROR_RESPONSES,
)
def register(
    request: Request,
    payload: RegisterRequest,
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> UserResponse:
    """Create a new ``free`` tier user with a bcrypt-hashed password."""
    _enforce_auth_rate_limit(
        request=request,
        redis_client=redis_client,
        clock=clock,
        action="register",
        limit=settings.AUTH_REGISTER_RATE_LIMIT_PER_MIN,
    )
    password_hash = hash_password(payload.password)
    user = store.create_user(payload.email, password_hash)
    if user is None:
        raise HTTPException(status_code=409, detail="Email already registered")
    return UserResponse(id=user["id"], email=user["email"], tier=user["tier"])


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate and issue JWT access + refresh tokens",
    responses=ERROR_RESPONSES,
)
def login(
    request: Request,
    payload: LoginRequest,
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> TokenResponse:
    """Authenticate email/password without revealing whether the email exists."""
    _enforce_auth_rate_limit(
        request=request,
        redis_client=redis_client,
        clock=clock,
        action="login",
        limit=settings.AUTH_LOGIN_RATE_LIMIT_PER_MIN,
    )
    user = store.get_user_by_email(payload.email)
    try:
        if user is None:
            verify_password(payload.password, _get_dummy_hash())
            raise _invalid_credentials()
        password_ok = verify_password(payload.password, user["password_hash"])
    except ValueError as exc:
        raise _invalid_credentials() from exc

    if not password_ok or not user.get("is_active", False):
        raise _invalid_credentials()

    access_token, _, _ = create_access_token(
        user["id"],
        user["tier"],
        redis_client=redis_client,
        clock=clock,
    )
    refresh_token, _, _ = create_refresh_token(
        user["id"],
        redis_client=redis_client,
        clock=clock,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_MINUTES * 60,
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Rotate a single-use refresh token",
    responses=ERROR_RESPONSES,
)
def refresh(
    payload: RefreshRequest,
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> TokenResponse:
    """Consume a valid refresh token atomically and return a fresh token pair."""
    try:
        claims = decode_token(
            payload.refresh_token,
            "refresh",
            redis_client=redis_client,
            clock=clock,
        )
        user_id = int(claims["sub"])
    except (TokenError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired refresh token",
            headers=_BEARER_HEADERS,
        ) from exc

    user = store.get_user_by_id(user_id)
    if user is None or not user.get("is_active", False):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired refresh token",
            headers=_BEARER_HEADERS,
        )

    try:
        new_access, new_refresh = rotate_refresh(
            payload.refresh_token,
            tier=user["tier"],
            redis_client=redis_client,
            clock=clock,
        )
    except TokenError as exc:
        raise HTTPException(
            status_code=401,
            detail=f"Refresh token {exc.reason}",
            headers=_BEARER_HEADERS,
        ) from exc

    return TokenResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_MINUTES * 60,
    )


@router.post(
    "/logout",
    status_code=204,
    summary="Revoke the current access token and optional refresh token",
    responses=ERROR_RESPONSES,
)
def logout(
    payload: LogoutRequest | None = Body(default=None),
    user: dict[str, Any] = Depends(require_user),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> Response:
    """Blacklist the current access token jti and delete an optional refresh key."""
    revoke_access(
        user["jti"],
        user["exp"],
        redis_client=redis_client,
        clock=clock,
    )
    if payload is not None and payload.refresh_token:
        try:
            r_claims = decode_token(
                payload.refresh_token,
                "refresh",
                redis_client=redis_client,
                clock=clock,
            )
            if r_claims["sub"] == str(user["id"]):
                redis_client.delete(f"refresh:{r_claims['jti']}")
        except TokenError:
            pass
    return Response(status_code=204)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Return the currently authenticated user",
    responses=ERROR_RESPONSES,
)
def me(user: dict[str, Any] = Depends(require_user)) -> UserResponse:
    """Return id, email, and live DB tier for the authenticated user."""
    return UserResponse(id=user["id"], email=user["email"], tier=user["tier"])


@router.post(
    "/ws-ticket",
    response_model=WsTicketResponse,
    summary="Issue a short-lived single-use WebSocket ticket",
    responses=ERROR_RESPONSES,
)
def create_ws_ticket(
    user: dict[str, Any] = Depends(require_user),
    redis_client: Any = Depends(get_redis_client),
) -> WsTicketResponse:
    """Store ``wsticket:{ticket}`` = user_id in Redis with a short TTL for ``/ws/prices``."""
    ticket = secrets.token_urlsafe(32)
    ttl = settings.WS_TICKET_TTL_SECONDS
    redis_client.set(f"wsticket:{ticket}", str(user["id"]), ex=ttl)
    return WsTicketResponse(ticket=ticket, expires_in=ttl)
