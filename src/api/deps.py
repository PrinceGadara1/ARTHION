"""
src/api/deps.py

FastAPI dependencies for per-request DataStore lifecycle and symbol validation.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
import time
from typing import Any

from fastapi import Request

from src.api.errors import StockNotFound
from src.api.schemas import VALID_SYMBOLS, normalize_symbol
from src.database import redis_cache
from src.database.data_store import DataStore


def get_store() -> Generator[DataStore, None, None]:
    """Yield a per-request DataStore and close it when the request completes."""
    store = DataStore()
    try:
        yield store
    finally:
        store.close()


def get_redis_client(request: Request) -> Any:
    """Return the configured Redis client (or app-level factory override for tests)."""
    factory: Callable[[], Any] | None = getattr(request.app.state, "redis_client_factory", None)
    return (factory or redis_cache.get_client)()


def get_clock(request: Request) -> Callable[[], float]:
    """Return the wall-clock function (injectable in tests via ``create_app``)."""
    clock: Callable[[], float] | None = getattr(request.app.state, "rate_limit_clock", None)
    return clock or time.time


def get_valid_symbol(symbol: str) -> str:
    """Normalize ``symbol`` (uppercase, strip ``.NS``) and verify NIFTY 50 membership."""
    cleaned = normalize_symbol(symbol)
    if not cleaned or cleaned not in VALID_SYMBOLS:
        raise StockNotFound(cleaned or symbol)
    return cleaned
