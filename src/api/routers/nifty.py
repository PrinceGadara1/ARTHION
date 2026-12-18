"""
src/api/routers/nifty.py

NIFTY 50 index prediction route (``GET /nifty/prediction``).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.deps import get_store
from src.api.schemas import ERROR_RESPONSES, NiftyPredictionResponse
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
