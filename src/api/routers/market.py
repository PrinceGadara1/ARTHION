"""
src/api/routers/market.py

Public market overview route (``GET /market/overview``) powering the Markets page.
Rate-limited per IP by ``RateLimitMiddleware`` only.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.deps import get_redis_client, get_store
from src.api.schemas import ERROR_RESPONSES, MarketOverviewResponse
from src.api.services.market_service import (
    IndexQuoteSource,
    MarketService,
    YFinanceIndexQuoteSource,
)
from src.database.data_store import DataStore

router = APIRouter(prefix="/market", tags=["market"])


def get_index_source() -> IndexQuoteSource:
    """Dependency returning the default yfinance-backed ``IndexQuoteSource``."""
    return YFinanceIndexQuoteSource()


@router.get(
    "/overview",
    response_model=MarketOverviewResponse,
    summary="Get market overview snapshot",
    description=(
        "Public endpoint powering the Markets page. Aggregates NIFTY 50 breadth, top 5 "
        "gainers and losers, sector performance (market-cap-weighted when all counted "
        "constituents have market_cap in fundamentals, otherwise equal-weighted), and "
        "daily NIFTY50/SENSEX index quotes. Rows with null day_change_pct are excluded "
        "from every calculation. Cached in Redis for 30 s (index quotes for 300 s)."
    ),
    tags=["market"],
    responses=ERROR_RESPONSES,
)
def get_market_overview(
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    index_source: IndexQuoteSource = Depends(get_index_source),
) -> MarketOverviewResponse:
    """Return the aggregated NIFTY 50 market overview snapshot."""
    return MarketService(
        store,
        redis_client=redis_client,
        index_source=index_source,
    ).get_overview()
