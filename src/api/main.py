"""
src/api/main.py

FastAPI application factory (``create_app``) and module-level ``app`` entrypoint.
Never import torch or chromadb at import time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import API_CORS_ORIGINS, API_PREFIX
from src.api.deps import get_store
from src.api.errors import register_exception_handlers
from src.api.rate_limit import RateLimitMiddleware
from src.api.routers.analysis import router as analysis_router
from src.api.routers.nifty import router as nifty_router
from src.api.routers.screener import router as screener_router
from src.api.routers.stocks import router as stocks_router
from src.api.schemas import ERROR_RESPONSES, HealthResponse, ServiceHealth
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

TAGS_METADATA = [
    {"name": "system", "description": "Service and backing-store health checks."},
    {"name": "stocks", "description": "NIFTY 50 universe overview, OHLCV bars, and stock profiles."},
    {"name": "signals", "description": "Pre-computed LightGBM trading signals, risk ratings, and SHAP drivers."},
    {"name": "news", "description": "Ticker-tagged financial news and VADER/FinBERT sentiment."},
    {"name": "nifty", "description": "NIFTY 50 index next-day direction forecast."},
    {"name": "screener", "description": "Multi-filter screener over NIFTY 50 stocks."},
    {"name": "analysis", "description": "On-demand asynchronous RAG + LLM stock analysis tasks."},
]


def _normalize_service_health(name: str, payload: Any) -> ServiceHealth:
    """Convert raw ``DataStore.check_connection()`` output into a uniform ServiceHealth."""
    if not isinstance(payload, dict):
        return ServiceHealth(status="down", details={})

    raw_status = str(payload.get("status", "")).lower()
    if name == "postgres":
        is_up = bool(payload.get("server_version")) or raw_status in ("connected", "up", "ok")
    else:
        is_up = raw_status in ("connected", "up", "ok")

    return ServiceHealth(
        status="up" if is_up else "down",
        details=payload,
    )


def create_app(
    *,
    redis_client_factory: Callable[[], Any] | None = None,
    rate_limit_clock: Callable[[], float] | None = None,
    store_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """Build and configure the StockX FastAPI application."""
    application = FastAPI(
        title="StockX API",
        version="0.1.0",
        description="Pre-computed NSE NIFTY 50 signals, forecasts, and RAG/LLM analysis API.",
        openapi_tags=TAGS_METADATA,
    )
    application.state.redis_client_factory = redis_client_factory
    application.state.rate_limit_clock = rate_limit_clock
    application.state.store_factory = store_factory

    # Register RateLimitMiddleware before CORSMiddleware so CORS stays outermost.
    application.add_middleware(
        RateLimitMiddleware,
        redis_client_factory=redis_client_factory,
        clock=rate_limit_clock,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=API_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    router = APIRouter(prefix=API_PREFIX)

    @router.get(
        "/health",
        response_model=HealthResponse,
        summary="Check backing store health",
        description=(
            "Report PostgreSQL/TimescaleDB, MongoDB, and Redis connectivity via DataStore. "
            "Returns HTTP 200 with status='degraded' when cache-only Redis is disconnected."
        ),
        tags=["system"],
        responses=ERROR_RESPONSES,
    )
    def health(store: DataStore = Depends(get_store)) -> HealthResponse:
        """Report PostgreSQL/TimescaleDB, MongoDB, and Redis health via DataStore."""
        raw_checks = store.check_connection()
        services = {
            name: _normalize_service_health(name, raw_checks.get(name))
            for name in ("postgres", "mongodb", "redis")
        }
        overall = "ok" if all(svc.status == "up" for svc in services.values()) else "degraded"
        return HealthResponse(status=overall, services=services)

    router.include_router(stocks_router)
    router.include_router(nifty_router)
    router.include_router(screener_router)
    router.include_router(analysis_router)
    application.include_router(router)
    logger.info("Initialized StockX FastAPI app (prefix=%s)", API_PREFIX)
    return application


app = create_app()
