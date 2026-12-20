"""
src/api/routers/stocks.py

Stock list and profile routes (``GET /stocks``, ``GET /stocks/{symbol}``).
Routes only validate inputs, invoke StockService, and return Pydantic schemas.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from src.api.deps import get_redis_client, get_store, get_valid_symbol, require_user_metered
from src.api.schemas import (
    ERROR_RESPONSES,
    OHLCVInterval,
    SimilarStocksResponse,
    StockListResponse,
    StockNewsResponse,
    StockOHLCVResponse,
    StockProfileResponse,
    StockSignalResponse,
)
from src.api.services.news_service import MAX_NEWS_DAYS, MAX_NEWS_LIMIT, NewsService
from src.api.services.signal_service import SignalService
from src.api.services.stock_service import MAX_PROFILE_DAYS, MAX_SIMILAR_LIMIT, StockService
from src.database.data_store import DataStore

router = APIRouter(prefix="/stocks", tags=["stocks"])


@router.get(
    "",
    response_model=StockListResponse,
    summary="List all NIFTY 50 stocks",
    description=(
        "Return all 50 configured NIFTY 50 symbols with latest close, 1-day percentage "
        "change, latest trading signal at the configured horizon, risk rating, and "
        "staleness flag. Symbols without DB rows are returned with null values."
    ),
    tags=["stocks"],
    responses=ERROR_RESPONSES,
)
def list_stocks(store: DataStore = Depends(get_store)) -> StockListResponse:
    """List all NIFTY 50 symbols with latest price, signal, risk, and staleness."""
    return StockService(store).list_stocks()


@router.get(
    "/{symbol}",
    response_model=StockProfileResponse,
    summary="Get stock profile",
    description=(
        "Return OHLCV price history (up to 750 days), fundamentals, latest technical "
        "indicators, validated LLM analysis (only when status == 'ok'), and the SEBI disclaimer."
    ),
    tags=["stocks"],
    responses=ERROR_RESPONSES,
)
def get_stock_profile(
    symbol: str = Depends(get_valid_symbol),
    days: Annotated[int, Query(ge=1, le=MAX_PROFILE_DAYS)] = 90,
    store: DataStore = Depends(get_store),
) -> StockProfileResponse:
    """Return OHLCV history, fundamentals, technicals, and validated analysis for a symbol."""
    return StockService(store).get_profile(symbol, days=days)


@router.get(
    "/{symbol}/ohlcv",
    response_model=StockOHLCVResponse,
    summary="Get stock OHLCV history",
    description="Return historical OHLCV bars for a NIFTY 50 symbol over the requested lookback window.",
    tags=["stocks"],
    responses=ERROR_RESPONSES,
)
def get_stock_ohlcv(
    symbol: str = Depends(get_valid_symbol),
    days: Annotated[int, Query(ge=1, le=MAX_PROFILE_DAYS)] = 90,
    interval: Annotated[OHLCVInterval, Query(description="OHLCV bar interval (daily).")] = OHLCVInterval.DAILY,
    store: DataStore = Depends(get_store),
) -> StockOHLCVResponse:
    """Return OHLCV price history bars for a validated NIFTY 50 symbol."""
    return StockService(store).get_ohlcv(symbol, days=days, interval=interval)


@router.get(
    "/{symbol}/similar",
    response_model=SimilarStocksResponse,
    summary="Get similar stocks by return correlation",
    description=(
        "Rank the other NIFTY 50 stocks by 1-year daily-return Pearson correlation "
        "(minimum 120 overlapping trading days) with a +0.15 ranking bonus for the "
        "same sector. Results are cached in Redis for 6 hours."
    ),
    tags=["stocks"],
    responses=ERROR_RESPONSES,
)
def get_similar_stocks(
    symbol: str = Depends(get_valid_symbol),
    limit: Annotated[int, Query(ge=1, le=MAX_SIMILAR_LIMIT)] = 5,
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
) -> SimilarStocksResponse:
    """Return peer stocks ranked by 1-year daily-return correlation plus sector bonus."""
    return StockService(store).get_similar(symbol, limit=limit, redis_client=redis_client)


@router.get(
    "/{symbol}/signal",
    response_model=StockSignalResponse,
    summary="Get latest trading signal",
    description=(
        "Requires authentication (Bearer access token). Free-tier callers are metered "
        "against the IST daily quota (FREE_DAILY_LIMIT); premium is unlimited. "
        "Return the latest pre-computed trading signal, calibrated class probabilities, "
        "risk rating, SHAP drivers, natural-language explanation, and SEBI disclaimer."
    ),
    tags=["signals"],
    responses=ERROR_RESPONSES,
)
def get_stock_signal(
    symbol: str = Depends(get_valid_symbol),
    store: DataStore = Depends(get_store),
    _user: dict[str, Any] = Depends(require_user_metered),
) -> StockSignalResponse:
    """Return the latest pre-computed trading signal and SHAP drivers for a symbol."""
    return SignalService(store).get_latest_signal(symbol)


@router.get(
    "/{symbol}/news",
    response_model=StockNewsResponse,
    summary="Get recent ticker news",
    description=(
        "Return recent MongoDB news articles tagged with the requested symbol, normalized "
        "with VADER/FinBERT sentiment (or null when unscored)."
    ),
    tags=["news"],
    responses=ERROR_RESPONSES,
)
def get_stock_news(
    symbol: str = Depends(get_valid_symbol),
    limit: Annotated[int, Query(ge=1, le=MAX_NEWS_LIMIT)] = 20,
    days: Annotated[int, Query(ge=1, le=MAX_NEWS_DAYS)] = 7,
    store: DataStore = Depends(get_store),
) -> StockNewsResponse:
    """Return recent ticker-tagged news articles and sentiment scores for a symbol."""
    return NewsService(store).get_recent_news(symbol, limit=limit, days=days)
