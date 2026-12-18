"""
src/api/routers/screener.py

NIFTY 50 stock screener route (``GET /screener``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BeforeValidator, Field

from src.api.deps import get_store
from src.api.schemas import (
    ERROR_RESPONSES,
    RiskLevel,
    ScreenerResponse,
    SectorStr,
    SignalLevel,
    empty_str_to_none,
)
from src.api.services.screener_service import ScreenerService
from src.database.data_store import DataStore

router = APIRouter(prefix="/screener", tags=["screener"])

OptionalSignalQuery = Annotated[SignalLevel | None, BeforeValidator(empty_str_to_none)]
OptionalRiskQuery = Annotated[RiskLevel | None, BeforeValidator(empty_str_to_none)]
OptionalConfidenceQuery = Annotated[
    Annotated[float, Field(ge=0.0, le=1.0)] | None,
    BeforeValidator(empty_str_to_none),
]
OptionalLimitQuery = Annotated[
    Annotated[int, Field(ge=1, le=50)] | None,
    BeforeValidator(empty_str_to_none),
]


@router.get(
    "",
    response_model=ScreenerResponse,
    summary="Screen NIFTY 50 stocks",
    description=(
        "Filter and rank NIFTY 50 stocks by signal strength (SELL < HOLD < BUY), "
        "maximum risk rating (Low < Medium < High), sector, and minimum confidence, "
        "sorted by confidence descending. Note: stocks with risk_rating='Unknown' "
        "(or missing risk) are excluded whenever max_risk is supplied."
    ),
    tags=["screener"],
    responses=ERROR_RESPONSES,
)
def screen_stocks(
    min_signal: Annotated[
        OptionalSignalQuery,
        Query(description="Minimum signal level (SELL < HOLD < BUY)."),
    ] = None,
    max_risk: Annotated[
        OptionalRiskQuery,
        Query(
            description=(
                "Maximum risk rating (Low < Medium < High). "
                "Stocks with risk 'Unknown' or missing risk are excluded whenever max_risk is given."
            )
        ),
    ] = None,
    sector: Annotated[
        SectorStr,
        Query(description="Case-insensitive NIFTY 50 sector name."),
    ] = None,
    min_confidence: Annotated[
        OptionalConfidenceQuery,
        Query(description="Minimum signal confidence in [0.0, 1.0]."),
    ] = None,
    limit: Annotated[
        OptionalLimitQuery,
        Query(description="Maximum number of results to return (1-50)."),
    ] = None,
    store: DataStore = Depends(get_store),
) -> ScreenerResponse:
    """Validate query parameters, run ScreenerService, and return ranked matches."""
    return ScreenerService(store).screen(
        min_signal=min_signal,
        max_risk=max_risk,
        sector=sector,
        min_confidence=min_confidence,
        limit=limit,
    )
