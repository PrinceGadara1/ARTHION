"""
src/api/routers/push.py

Web Push subscription management, public VAPID key lookup, and test notification
endpoints (B8). Never logs or returns ``VAPID_PRIVATE_KEY`` or subscription keys.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from config import settings
from src.api.deps import get_clock, get_redis_client, get_store, require_user
from src.api.rate_limit import check_rate_limit
from src.api.schemas import (
    ERROR_RESPONSES,
    PushDeleteRequest,
    PushPublicKeyResponse,
    PushSubscribeRequest,
    PushSubscriptionItem,
    PushTestResponse,
)
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/push", tags=["push"])


def _send_webpush(subscription: dict[str, Any], payload_json: str) -> None:
    """Send a Web Push notification using pywebpush and configured VAPID keys."""
    from pywebpush import webpush

    subscription_info = {
        "endpoint": subscription["endpoint"],
        "keys": {
            "p256dh": subscription["p256dh"],
            "auth": subscription["auth"],
        },
    }
    webpush(
        subscription_info=subscription_info,
        data=payload_json,
        vapid_private_key=settings.VAPID_PRIVATE_KEY,
        vapid_claims={"sub": settings.VAPID_SUBJECT},
    )


def _extract_status_code(exc: Exception) -> int | None:
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return int(status) if isinstance(status, int) else None


@router.get(
    "/public-key",
    response_model=PushPublicKeyResponse,
    summary="Return the server VAPID public key",
    responses=ERROR_RESPONSES,
)
def get_public_key() -> PushPublicKeyResponse:
    """Public endpoint returning only the base64url VAPID public key for browser subscribe."""
    if not settings.VAPID_PUBLIC_KEY:
        raise HTTPException(status_code=503, detail="Web Push is not configured")
    return PushPublicKeyResponse(public_key=settings.VAPID_PUBLIC_KEY)


@router.post(
    "/subscribe",
    response_model=PushSubscriptionItem,
    summary="Register or update a browser Web Push subscription",
    responses=ERROR_RESPONSES,
)
def subscribe_push(
    payload: PushSubscribeRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> PushSubscriptionItem:
    """
    Upsert a push subscription by ``endpoint`` (max 5 per user).
    On endpoint conflict, ownership transfers to the currently logged-in user
    because an endpoint identifies a single browser profile.
    """
    existing = store.list_push_subscriptions(user["id"])
    already_owned = any(row["endpoint"] == payload.endpoint for row in existing)
    if not already_owned and len(existing) >= settings.PUSH_MAX_SUBSCRIPTIONS_PER_USER:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Push subscription limit reached "
                f"(max {settings.PUSH_MAX_SUBSCRIPTIONS_PER_USER})"
            ),
        )

    raw_ua = request.headers.get("user-agent")
    user_agent = raw_ua[:512] if raw_ua else None
    row = store.upsert_push_subscription(
        user["id"],
        payload.endpoint,
        payload.keys.p256dh,
        payload.keys.auth,
        user_agent=user_agent,
    )
    return PushSubscriptionItem(
        id=int(row["id"]),
        endpoint=row["endpoint"],
        user_agent=row.get("user_agent"),
        created_at=row.get("created_at"),
        last_success_at=row.get("last_success_at"),
    )


@router.delete(
    "/subscribe",
    status_code=204,
    summary="Remove a Web Push subscription owned by the caller",
    responses=ERROR_RESPONSES,
)
def unsubscribe_push(
    payload: PushDeleteRequest,
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> Response:
    """Delete a subscription only if it belongs to the caller (returns 204 otherwise)."""
    store.delete_push_subscription(user["id"], payload.endpoint)
    return Response(status_code=204)


@router.post(
    "/test",
    response_model=PushTestResponse,
    summary="Send a test Web Push notification to the caller's subscriptions",
    responses=ERROR_RESPONSES,
)
def send_test_push(
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> PushTestResponse:
    """Rate-limited (3/hr per user) test push sent only to the caller's own subscriptions."""
    allowed, _remaining, _reset_at, retry_after = check_rate_limit(
        redis_client,
        namespace="push_test",
        client_id=f"user:{user['id']}",
        limit=settings.PUSH_TEST_RATE_LIMIT_PER_HOUR,
        window_seconds=3600,
        now=float(clock()),
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Test notification limit reached (3 per hour)",
            headers={"Retry-After": str(retry_after)},
        )

    if not settings.VAPID_PUBLIC_KEY or not settings.VAPID_PRIVATE_KEY:
        raise HTTPException(status_code=503, detail="Web Push is not configured")

    subscriptions = store.list_push_subscriptions(user["id"])
    payload_json = json.dumps(
        {
            "title": "ARTHION Test Alert",
            "body": "Web Push notifications are working on this browser.",
            "url": "/portfolio",
        }
    )

    sent = 0
    failed = 0
    removed = 0
    for sub in subscriptions:
        try:
            _send_webpush(sub, payload_json)
            store.mark_push_subscription_success(int(sub["id"]))
            sent += 1
        except Exception as exc:
            status_code = _extract_status_code(exc)
            if status_code in (404, 410):
                store.delete_push_subscription(user["id"], sub["endpoint"])
                removed += 1
                logger.info("Removed expired push subscription id=%s (HTTP %s)", sub["id"], status_code)
            else:
                failed += 1
                logger.warning("Failed sending test push to subscription id=%s: %s", sub["id"], type(exc).__name__)

    return PushTestResponse(sent=sent, failed=failed, removed=removed)
