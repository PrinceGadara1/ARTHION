"""
src/alerts/evaluator.py

Pure price alert evaluation and Web Push payload builder (B9).
No I/O, no DB, no network. Never includes user email or user ID in payloads.
"""

from __future__ import annotations

import math
from typing import Any


def is_triggered(direction: str, target: float, price: float) -> bool:
    """Return True if *price* satisfies the alert condition for *direction* and *target*."""
    try:
        target_f = float(target)
        price_f = float(price)
    except (TypeError, ValueError):
        return False

    if not math.isfinite(target_f) or not math.isfinite(price_f):
        return False
    if target_f <= 0 or price_f <= 0:
        return False

    clean_dir = str(direction).strip().lower()
    if clean_dir == "above":
        return price_f >= target_f
    if clean_dir == "below":
        return price_f <= target_f
    return False


def build_payload(
    symbol: str,
    direction: str,
    target: float,
    price: float,
    *,
    alert_id: int | str | None = None,
) -> dict[str, Any]:
    """
    Build a Web Push JSON payload for a triggered alert.
    Explicitly states that the quote is delayed and omits all user PII.
    """
    clean_symbol = str(symbol).strip().upper().removesuffix(".NS")
    clean_dir = str(direction).strip().lower()
    comparator = "at or above" if clean_dir == "above" else "at or below"
    tag = f"alert-{alert_id}" if alert_id is not None else f"alert-{clean_symbol}"

    return {
        "title": f"{clean_symbol} price alert",
        "body": (
            f"{clean_symbol} reached ₹{float(price):,.2f} "
            f"({comparator} your ₹{float(target):,.2f} target). Delayed quote."
        ),
        "url": f"/stocks/{clean_symbol}",
        "tag": tag,
    }
