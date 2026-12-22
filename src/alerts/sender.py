"""
src/alerts/sender.py

Web Push delivery wrapper around pywebpush (B9).
Classifies outcomes into ``ok``, ``gone``, ``retryable``, or ``failed``.
Never logs VAPID private keys or subscriber encryption keys.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

PushResult = Literal["ok", "gone", "retryable", "failed"]


def _extract_http_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return int(status) if isinstance(status, int) else None


def classify_error(exc: Exception) -> PushResult:
    """Map a push delivery exception to ``gone``, ``retryable``, or ``failed``."""
    status = _extract_http_status(exc)
    if status in (404, 410):
        return "gone"
    if status == 429 or (status is not None and 500 <= status <= 599):
        return "retryable"
    if status is not None and 400 <= status <= 499:
        return "failed"

    # Connection/timeout errors without an HTTP response are retryable.
    if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
        return "retryable"

    try:
        from requests.exceptions import RequestException

        if isinstance(exc, RequestException):
            return "retryable"
    except ImportError:
        pass

    return "failed"


def send_push(
    subscription: dict[str, Any],
    payload: dict[str, Any] | str,
    vapid: dict[str, str] | None = None,
    *,
    ttl: int = 300,
    urgency: str = "normal",
) -> PushResult:
    """
    Deliver a Web Push message to a single browser subscription via ``pywebpush``.
    Returns one of: ``"ok"``, ``"gone"``, ``"retryable"``, ``"failed"``.
    """
    vapid_cfg = vapid or {}
    private_key = vapid_cfg.get("private_key", settings.VAPID_PRIVATE_KEY)
    subject = vapid_cfg.get("subject", settings.VAPID_SUBJECT)
    if not private_key or not subject:
        logger.warning("send_push: VAPID keys are not configured")
        return "failed"

    endpoint = subscription.get("endpoint")
    p256dh = subscription.get("p256dh")
    auth = subscription.get("auth")
    if not endpoint or not p256dh or not auth:
        return "failed"

    data = payload if isinstance(payload, str) else json.dumps(payload)
    subscription_info = {
        "endpoint": endpoint,
        "keys": {
            "p256dh": p256dh,
            "auth": auth,
        },
    }

    try:
        from pywebpush import webpush

        webpush(
            subscription_info=subscription_info,
            data=data,
            vapid_private_key=private_key,
            vapid_claims={"sub": subject},
            ttl=ttl,
            headers={"Urgency": urgency},
        )
        return "ok"
    except Exception as exc:
        result = classify_error(exc)
        logger.debug(
            "send_push: delivery classified as %s (%s)",
            result,
            type(exc).__name__,
        )
        return result
