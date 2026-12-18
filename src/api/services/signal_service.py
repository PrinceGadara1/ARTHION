"""
src/api/services/signal_service.py

Service layer for serving pre-computed per-stock trading signals and SHAP
drivers from DataStore.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from fastapi import HTTPException

from config.settings import SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.schemas import (
    StockSignalResponse,
    clean_str,
    coerce_optional_date,
    coerce_optional_float,
    compute_is_stale,
)
from src.database.data_store import DataStore


def _preserve_json_value(val: Any) -> Any:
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


class SignalService:
    """Read-only business logic for per-stock trading signals."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def get_latest_signal(
        self,
        symbol: str,
        reference_date: date | None = None,
    ) -> StockSignalResponse:
        """
        Fetch the latest pre-computed signal for ``symbol``.
        Raises HTTP 404 (``"No signal for <SYMBOL>"``) if no signal exists.
        """
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        df = self._store.get_latest_signals(clean_sym)
        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No signal for {clean_sym}")

        selected_df = df
        if "horizon_days" in selected_df.columns:
            preferred = selected_df[selected_df["horizon_days"] == SIGNAL_HORIZON_DAYS]
            if not preferred.empty:
                selected_df = preferred
        if "trade_date" in selected_df.columns:
            selected_df = selected_df.sort_values("trade_date", ascending=False)

        row = selected_df.iloc[0].to_dict()
        trade_date = coerce_optional_date(row.get("trade_date"))
        if trade_date is None:
            raise HTTPException(status_code=404, detail=f"No signal for {clean_sym}")

        raw_horizon = row.get("horizon_days")
        horizon_days = int(raw_horizon) if raw_horizon is not None and not pd.isna(raw_horizon) else SIGNAL_HORIZON_DAYS

        return StockSignalResponse(
            symbol=clean_sym,
            trade_date=trade_date,
            horizon_days=horizon_days,
            signal=clean_str(row.get("signal")) or "HOLD",
            confidence=coerce_optional_float(row.get("confidence")),
            p_buy=coerce_optional_float(row.get("p_buy")),
            p_hold=coerce_optional_float(row.get("p_hold")),
            p_sell=coerce_optional_float(row.get("p_sell")),
            risk_score=coerce_optional_float(row.get("risk_score")),
            risk_rating=clean_str(row.get("risk_rating")),
            drivers=_preserve_json_value(row.get("drivers")),
            explanation=clean_str(row.get("explanation")),
            model_version=clean_str(row.get("model_version")),
            is_stale=bool(compute_is_stale(trade_date, reference_date)),
            disclaimer=SEBI_DISCLAIMER,
        )
