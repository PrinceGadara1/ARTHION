"""
src/api/routers/watchlist.py

Per-user saved NIFTY 50 watchlist endpoints (B7).
All routes require authentication (``require_user``, NOT metered) and stay
sync ``def`` so FastAPI executes DataStore calls in the threadpool.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response

from src.api.deps import get_store, get_valid_symbol, require_user
from src.api.schemas import (
    ERROR_RESPONSES,
    WatchlistItem,
    WatchlistItemResponse,
    WatchlistQuoteItem,
    WatchlistQuotesResponse,
    WatchlistResponse,
)
from src.api.services.stock_service import StockService
from src.database.data_store import DataStore

router = APIRouter(prefix="/watchlist", tags=["watchlist"])

WATCHLIST_MAX_ITEMS = 50


@router.get(
    "",
    response_model=WatchlistResponse,
    summary="List the authenticated user's watchlist symbols",
    responses=ERROR_RESPONSES,
)
def get_watchlist(
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> WatchlistResponse:
    """Return all saved watchlist entries scoped to the authenticated user."""
    rows = store.get_watchlist(user["id"])
    items = [WatchlistItem(symbol=row["symbol"], added_at=row.get("added_at")) for row in rows]
    return WatchlistResponse(count=len(items), items=items)


@router.get(
    "/quotes",
    response_model=WatchlistQuotesResponse,
    summary="List the authenticated user's watchlist joined with latest quotes",
    responses=ERROR_RESPONSES,
)
def get_watchlist_quotes(
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> WatchlistQuotesResponse:
    """Join the user's watchlist symbols with latest close, change, signal, confidence, and risk."""
    rows = store.get_watchlist(user["id"])
    if not rows:
        return WatchlistQuotesResponse(count=0, items=[])

    list_resp = StockService(store).list_stocks()
    by_symbol = {item.symbol: item for item in list_resp.stocks}

    items: list[WatchlistQuoteItem] = []
    for row in rows:
        sym = row["symbol"]
        quote = by_symbol.get(sym)
        items.append(
            WatchlistQuoteItem(
                symbol=sym,
                added_at=row.get("added_at"),
                sector=quote.sector if quote else None,
                close=quote.close if quote else None,
                day_change_pct=quote.day_change_pct if quote else None,
                signal=quote.signal if quote else None,
                confidence=quote.confidence if quote else None,
                risk_rating=quote.risk_rating if quote else None,
                as_of=quote.as_of if quote else None,
                is_stale=quote.is_stale if quote else None,
            )
        )
    return WatchlistQuotesResponse(count=len(items), items=items)


@router.put(
    "/{symbol}",
    response_model=WatchlistItemResponse,
    status_code=201,
    summary="Idempotently add a NIFTY 50 symbol to the user's watchlist",
    responses={
        200: {"model": WatchlistItemResponse, "description": "Symbol was already in watchlist"},
        201: {"model": WatchlistItemResponse, "description": "Symbol added to watchlist"},
        **ERROR_RESPONSES,
    },
)
def add_watchlist_item(
    response: Response,
    symbol: str = Depends(get_valid_symbol),
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> WatchlistItemResponse:
    """Add ``symbol`` to the user's watchlist (max 50 items); returns 201 if new, 200 if present."""
    existing = store.get_watchlist(user["id"])
    if any(row["symbol"] == symbol for row in existing):
        response.status_code = 200
        return WatchlistItemResponse(symbol=symbol, added=False)

    if len(existing) >= WATCHLIST_MAX_ITEMS:
        raise HTTPException(
            status_code=409,
            detail=f"Watchlist limit reached (max {WATCHLIST_MAX_ITEMS} items)",
        )

    created = store.add_watchlist_item(user["id"], symbol)
    response.status_code = 201 if created else 200
    return WatchlistItemResponse(symbol=symbol, added=created)


@router.delete(
    "/{symbol}",
    status_code=204,
    summary="Remove a symbol from the user's watchlist (idempotent)",
    responses=ERROR_RESPONSES,
)
def remove_watchlist_item(
    symbol: str = Depends(get_valid_symbol),
    user: dict[str, Any] = Depends(require_user),
    store: DataStore = Depends(get_store),
) -> Response:
    """Remove ``symbol`` from the user's watchlist; returns 204 even if absent."""
    store.remove_watchlist_item(user["id"], symbol)
    return Response(status_code=204)
