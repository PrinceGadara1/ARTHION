"""
src/api/services/nifty_service.py

Service layer for serving the latest pre-computed NIFTY 50 next-day forecast.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from fastapi import HTTPException

from config.settings import SEBI_DISCLAIMER
from src.api.schemas import (
    NiftyPredictionResponse,
    ProbInterval,
    clean_str,
    coerce_optional_date,
    coerce_optional_float,
    compute_is_stale,
)
from src.database.data_store import DataStore


def _preserve_narrative(val: Any) -> dict[str, Any] | None:
    if isinstance(val, dict):
        return val
    return None


def _preserve_drivers(val: Any) -> Any:
    if val is None or val is pd.NaT:
        return None
    if isinstance(val, (list, dict)):
        return val
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


class NiftyService:
    """Read-only business logic for NIFTY 50 next-day predictions."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def get_latest_prediction(
        self,
        reference_date: date | None = None,
    ) -> NiftyPredictionResponse:
        """
        Return the most recent NIFTY prediction from TimescaleDB with its
        cross-seed ensemble spread interval clipped to ``[0, 1]``.
        """
        df = self._store.get_latest_nifty_prediction()
        if df is None or df.empty:
            raise HTTPException(status_code=404, detail="No NIFTY prediction available")

        row = df.iloc[0].to_dict()
        trade_date = coerce_optional_date(row.get("trade_date"))
        prob_up = coerce_optional_float(row.get("prob_up"))
        if trade_date is None or prob_up is None:
            raise HTTPException(status_code=404, detail="No NIFTY prediction available")

        prob_std = coerce_optional_float(row.get("prob_std"))
        interval: ProbInterval | None = None
        if prob_std is not None:
            std_nonneg = max(0.0, prob_std)
            low = max(0.0, min(1.0, prob_up - std_nonneg))
            high = max(0.0, min(1.0, prob_up + std_nonneg))
            interval = ProbInterval(low=round(low, 6), high=round(high, 6))

        return NiftyPredictionResponse(
            trade_date=trade_date,
            direction=clean_str(row.get("direction")) or ("UP" if prob_up >= 0.5 else "DOWN"),
            prob_up=prob_up,
            confidence=coerce_optional_float(row.get("confidence")),
            interval=interval,
            drivers=_preserve_drivers(row.get("drivers")),
            narrative=_preserve_narrative(row.get("narrative")),
            model_version=clean_str(row.get("model_version")),
            is_stale=bool(compute_is_stale(trade_date, reference_date)),
            disclaimer=SEBI_DISCLAIMER,
        )
