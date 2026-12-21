"""
src/api/routers/nifty.py

NIFTY 50 index prediction and macro factor routes
(``GET /nifty/prediction``, ``GET /nifty/macro``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.deps import get_redis_client, get_store
from src.api.schemas import ERROR_RESPONSES, NiftyMacroResponse, NiftyPredictionResponse
from src.api.services.nifty_service import NiftyService
from src.database.data_store import DataStore

router = APIRouter(prefix="/nifty", tags=["nifty"])


@router.get(
    "/prediction",
    response_model=NiftyPredictionResponse,
    summary="Get latest NIFTY 50 forecast",
    description=(
        "Return the latest pre-computed NIFTY 50 next-day direction forecast, calibrated "
        "probability, cross-seed ensemble spread interval, SHAP drivers, nullable narrative, "
        "staleness flag, and SEBI disclaimer."
    ),
    tags=["nifty"],
    responses=ERROR_RESPONSES,
)
def get_nifty_prediction(store: DataStore = Depends(get_store)) -> NiftyPredictionResponse:
    """Return the latest pre-computed NIFTY 50 next-day prediction."""
    return NiftyService(store).get_latest_prediction()


@router.get(
    "/macro",
    response_model=NiftyMacroResponse,
    summary="Get macro factor cards and FII/DII flows",
    description=(
        "Public endpoint returning daily macro factor cards (SPX, INDIAVIX, USDINR, BRENT) "
        "with the last 30 valid trading sessions each from ``macro_daily`` (missing series "
        "and null closes are omitted, never defaulted to 0), plus the last 10 sessions of "
        "FII/DII cash-market net flows and their 5-session sums from ``fii_dii_flows`` "
        "(unit: INR crore, as stored). Cached in Redis for 5 minutes."
    ),
    tags=["nifty"],
    responses=ERROR_RESPONSES,
)
def get_nifty_macro(
    store: DataStore = Depends(get_store),
    redis_client: Any = Depends(get_redis_client),
) -> NiftyMacroResponse:
    """Return macro factor cards and recent FII/DII net flows."""
    return NiftyService(store).get_macro(redis_client=redis_client)
