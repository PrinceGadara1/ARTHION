"""
src/api/routers/analysis.py

On-demand LLM stock analysis routes:
- ``POST /analysis/generate`` (202 queued)
- ``GET /analysis/status/{task_id}``
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Request

from src.api.deps import get_clock, get_redis_client, get_store, require_premium
from src.api.schemas import (
    ERROR_RESPONSES,
    AnalysisGenerateRequest,
    AnalysisGenerateResponse,
    AnalysisTaskStatusResponse,
)
from src.api.services.analysis_service import AnalysisService
from src.database.data_store import DataStore

router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.post(
    "/generate",
    response_model=AnalysisGenerateResponse,
    status_code=202,
    summary="Queue on-demand LLM stock analysis",
    description=(
        "Requires premium subscription (Bearer access token). "
        "Queue an asynchronous RAG + LLM analysis task for a NIFTY 50 symbol using "
        "its latest signal trade_date. Deduplicates concurrent queued/running tasks "
        "per symbol and enforces a per-user cap of 5 generations per hour."
    ),
    tags=["analysis"],
    responses=ERROR_RESPONSES,
)
def generate_analysis(
    payload: AnalysisGenerateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user: dict[str, Any] = Depends(require_premium),
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> AnalysisGenerateResponse:
    """Queue an on-demand LLM analysis task for a NIFTY 50 symbol."""
    service = AnalysisService(
        store,
        redis_client,
        redis_factory=getattr(request.app.state, "redis_client_factory", None),
        store_factory=getattr(request.app.state, "store_factory", None),
        clock=clock,
    )
    return service.enqueue_generation(
        payload.symbol,
        client_id=f"user:{user['id']}",
        background_tasks=background_tasks,
    )


@router.get(
    "/status/{task_id}",
    response_model=AnalysisTaskStatusResponse,
    summary="Get analysis task status",
    description=(
        "Requires premium subscription (Bearer access token). "
        "Poll the Redis-backed status (queued, running, done, or failed) of an "
        "on-demand LLM analysis task. Populates result from stock_analysis only when done."
    ),
    tags=["analysis"],
    responses=ERROR_RESPONSES,
)
def get_analysis_status(
    task_id: str,
    _user: dict[str, Any] = Depends(require_premium),
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
    clock: Callable[[], float] = Depends(get_clock),
) -> AnalysisTaskStatusResponse:
    """Check status and retrieve completed analysis for a queued task."""
    return AnalysisService(store, redis_client, clock=clock).get_status(task_id)
