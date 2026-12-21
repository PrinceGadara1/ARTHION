"""
src/api/services/nifty_service.py

Service layer for serving the latest pre-computed NIFTY 50 next-day forecast.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from fastapi import HTTPException

from config import settings
from config.settings import MACRO_SERIES_TICKERS, SEBI_DISCLAIMER
from src.api.schemas import (
    FiiDiiFlowPoint,
    FlowsSummary,
    MacroFactorCard,
    MacroSeriesPoint,
    NiftyMacroResponse,
    NiftyPredictionResponse,
    ProbInterval,
    clean_str,
    coerce_optional_date,
    coerce_optional_float,
    compute_is_stale,
)
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

MACRO_CACHE_KEY = "nifty:macro"
MACRO_SERIES_WINDOW = 30
FLOWS_WINDOW = 10
FLOWS_SUMMARY_WINDOW = 5

MACRO_CARD_META: dict[str, tuple[str, str]] = {
    "SPX": ("S&P 500", "pts"),
    "INDIAVIX": ("India VIX", "%"),
    "USDINR": ("USD/INR", "INR"),
    "BRENT": ("Brent crude", "USD/bbl"),
}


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

    def get_macro(self, redis_client: Any = None) -> NiftyMacroResponse:
        """
        Return macro factor cards (last 30 valid sessions each) and recent FII/DII
        flows (last 10 sessions, 5-session net sum in INR crore), cached in Redis.
        """
        if redis_client is not None:
            try:
                cached = redis_client.get(MACRO_CACHE_KEY)
                if cached:
                    raw = cached.decode("utf-8") if isinstance(cached, bytes) else str(cached)
                    return NiftyMacroResponse.model_validate_json(raw)
            except Exception as exc:
                logger.warning("Failed to read Redis cache %s: %s", MACRO_CACHE_KEY, exc)

        series_keys = list(MACRO_SERIES_TICKERS.keys())
        macro_df = self._store.get_macro(series=series_keys)
        flows_df = self._store.get_fii_dii()

        cards = self._build_macro_cards(macro_df, series_keys)
        flows = self._build_flows(flows_df)
        flows_summary = self._compute_flows_summary(flows)

        all_dates = [card.as_of for card in cards] + [pt.trade_date for pt in flows]
        as_of = max(all_dates) if all_dates else None

        response = NiftyMacroResponse(
            as_of=as_of,
            cards=cards,
            flows=flows,
            flows_summary=flows_summary,
            disclaimer=SEBI_DISCLAIMER,
        )

        if redis_client is not None:
            try:
                redis_client.set(
                    MACRO_CACHE_KEY,
                    response.model_dump_json(),
                    ex=settings.NIFTY_MACRO_CACHE_TTL,
                )
            except Exception as exc:
                logger.warning("Failed to write Redis cache %s: %s", MACRO_CACHE_KEY, exc)

        return response

    @staticmethod
    def _build_macro_cards(
        macro_df: pd.DataFrame | None,
        series_keys: list[str],
    ) -> list[MacroFactorCard]:
        if macro_df is None or macro_df.empty:
            return []

        by_series: dict[str, dict[date, float]] = {}
        for rec in macro_df.to_dict("records"):
            key = clean_str(rec.get("series"))
            if not key:
                continue
            key = key.upper()
            trade_date = coerce_optional_date(rec.get("trade_date"))
            close = coerce_optional_float(rec.get("close"))
            if trade_date is None or close is None:
                continue
            by_series.setdefault(key, {})[trade_date] = round(close, 4)

        cards: list[MacroFactorCard] = []
        for key in series_keys:
            points_map = by_series.get(key.upper())
            if not points_map:
                continue

            ordered = sorted(points_map.items(), key=lambda item: item[0])[-MACRO_SERIES_WINDOW:]
            if not ordered:
                continue

            latest_date, latest_val = ordered[-1]
            prev_val = ordered[-2][1] if len(ordered) >= 2 else None
            change = round(latest_val - prev_val, 4) if prev_val is not None else None
            change_pct = (
                round(((latest_val - prev_val) / prev_val) * 100.0, 4)
                if prev_val is not None and prev_val != 0.0
                else None
            )

            label, unit = MACRO_CARD_META.get(key.upper(), (key.upper(), ""))
            cards.append(
                MacroFactorCard(
                    key=key.upper(),
                    label=label,
                    unit=unit,
                    latest=latest_val,
                    prev=prev_val,
                    change=change,
                    change_pct=change_pct,
                    as_of=latest_date,
                    series=[MacroSeriesPoint(date=d, value=v) for d, v in ordered],
                )
            )
        return cards

    @staticmethod
    def _build_flows(flows_df: pd.DataFrame | None) -> list[FiiDiiFlowPoint]:
        if flows_df is None or flows_df.empty:
            return []

        by_date: dict[date, tuple[float | None, float | None]] = {}
        for rec in flows_df.to_dict("records"):
            trade_date = coerce_optional_date(rec.get("trade_date"))
            if trade_date is None:
                continue
            fii_net = coerce_optional_float(rec.get("fii_net"))
            dii_net = coerce_optional_float(rec.get("dii_net"))
            if fii_net is None and dii_net is None:
                continue
            by_date[trade_date] = (
                round(fii_net, 2) if fii_net is not None else None,
                round(dii_net, 2) if dii_net is not None else None,
            )

        ordered = sorted(by_date.items(), key=lambda item: item[0])[-FLOWS_WINDOW:]
        return [
            FiiDiiFlowPoint(trade_date=d, fii_net=fii, dii_net=dii)
            for d, (fii, dii) in ordered
        ]

    @staticmethod
    def _compute_flows_summary(flows: list[FiiDiiFlowPoint]) -> FlowsSummary:
        if not flows:
            return FlowsSummary(fii_net_5d=None, dii_net_5d=None)
        recent = flows[-FLOWS_SUMMARY_WINDOW:]
        fii_vals = [pt.fii_net for pt in recent if pt.fii_net is not None]
        dii_vals = [pt.dii_net for pt in recent if pt.dii_net is not None]
        return FlowsSummary(
            fii_net_5d=round(sum(fii_vals), 2) if fii_vals else None,
            dii_net_5d=round(sum(dii_vals), 2) if dii_vals else None,
        )
