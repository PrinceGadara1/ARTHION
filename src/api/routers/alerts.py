"""
src/api/routers/alerts.py

Per-user price alert CRUD endpoints (B8).
All routes require authentication (``require_user``) and scope queries by ``user_id``.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response

from config import settings
from src.api.deps import get_store, require_user
from src.api.errors import StockNotFound
from src.api.schemas import (
    AlertCreateRequest,
    AlertItem,
    AlertsListResponse,
    AlertUpdateRequest,
    ERROR_RESPONSES,
    VALID_SYMBOLS,
    normalize_symbol,
)
from src.api.services.stock_service import StockService
from src.database.data_store import DataStore

router = APIRouter(prefix="/alerts", tags=["alerts"])

_MIN_PRICE_FACTOR = 0.2
_MAX_PRICE_FACTOR = 5.0


def _tier_alert_limit(user: dict[str, Any]) -> int:
    if user.get("tier") == "premium":
        return settings.ALERT_LIMIT_PREMIUM
    return settings.ALERT_LIMIT_FREE


def _to_alert_item(row: dict[str, Any]) -> AlertItem:
    return AlertItem(
        id=int(row["id"]),
        symbol=row["symbol"],
        direction=row["direction"],
        target_price=float(row["target_price"]),
        status=row["status"],
        created_at=row.get("created_at"),
        triggered_at=row.get("triggered_at"),
        triggered_price=row.get("triggered_price"),
    )


@router.get(
    "",
    response_model=AlertsListResponse,
    summary="List the authenticated user's price alerts",
    responses=ERROR_RESPONSES,
)
def list_alerts(
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> AlertsListResponse:
    """Return all price alerts owned by the caller along with active count and tier limit."""
    rows = store.list_alerts(user["id"])
    items = [_to_alert_item(row) for row in rows]
    active_count = sum(1 for item in items if item.status == "active")
    return AlertsListResponse(
        count=len(items),
        active_count=active_count,
        limit=_tier_alert_limit(user),
        items=items,
    )


@router.post(
    "",
    response_model=AlertItem,
    status_code=201,
    summary="Create a new price alert",
    responses={
        403: {"description": "Alert limit reached for user tier"},
        **ERROR_RESPONSES,
    },
)
def create_alert(
    payload: AlertCreateRequest,
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> AlertItem:
    """Create a validated price alert subject to tier limits and price sanity bounds."""
    symbol = normalize_symbol(payload.symbol)
    if not symbol or symbol not in VALID_SYMBOLS:
        raise StockNotFound(symbol or payload.symbol)

    if not math.isfinite(payload.target_price) or payload.target_price <= 0:
        raise HTTPException(status_code=422, detail="target_price must be positive")

    limit = _tier_alert_limit(user)
    if store.count_active_alerts(user["id"]) >= limit:
        raise HTTPException(status_code=403, detail="Alert limit reached")

    # Sanity-check target price against 0.2x..5x of latest close to catch typos.
    list_resp = StockService(store).list_stocks()
    quote = next((item for item in list_resp.stocks if item.symbol == symbol), None)
    if quote is not None and quote.close is not None and quote.close > 0:
        low_bound = quote.close * _MIN_PRICE_FACTOR
        high_bound = quote.close * _MAX_PRICE_FACTOR
        if payload.target_price < low_bound or payload.target_price > high_bound:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"target_price must be between {low_bound:.2f} (0.2x) "
                    f"and {high_bound:.2f} (5x) of latest close ({quote.close:.2f})"
                ),
            )

    created = store.create_alert(
        user["id"],
        symbol,
        payload.direction,
        payload.target_price,
    )
    return _to_alert_item(created)


@router.patch(
    "/{alert_id}",
    response_model=AlertItem,
    summary="Cancel or re-arm a price alert",
    responses={
        403: {"description": "Alert limit reached when re-arming"},
        **ERROR_RESPONSES,
    },
)
def update_alert(
    alert_id: int,
    payload: AlertUpdateRequest,
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> AlertItem:
    """Cancel or re-arm an alert owned by the caller (404 if missing or owned by another user)."""
    existing = store.get_alert_by_id(user["id"], alert_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Alert not found")

    if payload.status == "active" and existing.get("status") != "active":
        limit = _tier_alert_limit(user)
        if store.count_active_alerts(user["id"]) >= limit:
            raise HTTPException(status_code=403, detail="Alert limit reached")

    updated = store.update_alert_status(user["id"], alert_id, payload.status)
    if updated is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return _to_alert_item(updated)


@router.delete(
    "/{alert_id}",
    status_code=204,
    summary="Delete a price alert",
    responses=ERROR_RESPONSES,
)
def delete_alert(
    alert_id: int,
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> Response:
    """Delete an alert owned by the caller (404 if missing or owned by another user)."""
    deleted = store.delete_alert(user["id"], alert_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Alert not found")
    return Response(status_code=204)
