"""
src/api/main.py

FastAPI application factory (``create_app``) and module-level ``app`` entrypoint.
Never import torch or chromadb at import time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from config.settings import API_CORS_ORIGINS, API_PREFIX
from src.api.deps import get_store
from src.api.errors import register_exception_handlers
from src.api.rate_limit import RateLimitMiddleware
from src.api.routers.alerts import router as alerts_router
from src.api.routers.analysis import router as analysis_router
from src.api.routers.auth import router as auth_router
from src.api.routers.market import router as market_router
from src.api.routers.nifty import router as nifty_router
from src.api.routers.push import router as push_router
from src.api.routers.screener import router as screener_router
from src.api.routers.stocks import router as stocks_router
from src.api.routers.stream import router as stream_router
from src.api.routers.watchlist import router as watchlist_router
from src.api.schemas import ERROR_RESPONSES, HealthResponse, ServiceHealth
from src.database import postgres
from src.database.data_store import DataStore
from src.streaming.hub import PriceHub
from src.utils.logger import get_logger

logger = get_logger(__name__)

TAGS_METADATA = [
    {"name": "system", "description": "Service and backing-store health checks."},
    {"name": "auth", "description": "User registration, JWT login, token rotation, and logout."},
    {"name": "stocks", "description": "NIFTY 50 universe overview, OHLCV bars, and stock profiles."},
    {"name": "market", "description": "Market overview, breadth, top movers, sector performance, and benchmark indices."},
    {"name": "signals", "description": "Pre-computed LightGBM trading signals, risk ratings, and SHAP drivers."},
    {"name": "news", "description": "Ticker-tagged financial news and VADER/FinBERT sentiment."},
    {"name": "nifty", "description": "NIFTY 50 index next-day direction forecast."},
    {"name": "screener", "description": "Multi-filter screener over NIFTY 50 stocks."},
    {"name": "watchlist", "description": "Per-user saved NIFTY 50 watchlist items and quotes."},
    {"name": "alerts", "description": "Per-user price alerts with tier limits."},
    {"name": "push", "description": "Web Push subscriptions, VAPID public key, and test notifications."},
    {"name": "analysis", "description": "On-demand asynchronous RAG + LLM stock analysis tasks."},
    {"name": "stream", "description": "Real-time WebSocket price feed backed by Redis pub/sub."},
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


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Validate required secrets, start/stop PriceHub, and dispose PostgreSQL pool."""
    settings.require_jwt_secret()
    settings.require_production_secrets()
    hub: PriceHub = application.state.hub
    await hub.start()
    try:
        yield
    finally:
        try:
            await hub.stop()
        except Exception as exc:
            logger.warning("Failed stopping PriceHub on shutdown: %s", exc)
        try:
            postgres.get_engine().dispose()
            logger.info("Disposed shared PostgreSQL engine pool on shutdown")
        except Exception as exc:
            logger.warning("Failed disposing PostgreSQL engine on shutdown: %s", exc)


def create_app(
    *,
    redis_client_factory: Callable[[], Any] | None = None,
    rate_limit_clock: Callable[[], float] | None = None,
    store_factory: Callable[[], Any] | None = None,
    async_redis_factory: Callable[[], Any] | None = None,
    hub: PriceHub | None = None,
) -> FastAPI:
    """Build and configure the ARTHION FastAPI application."""
    application = FastAPI(
        title="ARTHION API",
        version="0.1.0",
        description="Beyond Data. Into Intelligence. AI-powered equity research, quantitative analytics and predictive market intelligence for NSE NIFTY 50.",
        openapi_tags=TAGS_METADATA,
        lifespan=_lifespan,
    )
    application.state.redis_client_factory = redis_client_factory
    application.state.rate_limit_clock = rate_limit_clock
    application.state.store_factory = store_factory
    application.state.hub = hub or PriceHub(async_redis_factory=async_redis_factory)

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

    router.include_router(auth_router)
    router.include_router(market_router)
    router.include_router(stocks_router)
    router.include_router(nifty_router)
    router.include_router(screener_router)
    router.include_router(watchlist_router)
    router.include_router(alerts_router)
    router.include_router(push_router)
    router.include_router(analysis_router)
    application.include_router(router)
    application.include_router(stream_router)
    logger.info("Initialized ARTHION FastAPI app (prefix=%s)", API_PREFIX)
    return application


app = create_app()
