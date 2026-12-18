"""
src/api/services/screener_service.py

Pure filtering logic and service wrapper for ``GET /api/v1/screener``.
Reuses the single-query bulk loader from ``StockService.list_stocks()``.
"""

from __future__ import annotations

from collections.abc import Sequence

from config.settings import SEBI_DISCLAIMER
from src.api.schemas import (
    RiskLevel,
    ScreenerFilters,
    ScreenerResponse,
    SignalLevel,
    StockListItem,
    validate_sector,
)
from src.api.services.stock_service import StockService
from src.database.data_store import DataStore


def _parse_signal(raw: str | None) -> SignalLevel | None:
    if raw is None:
        return None
    try:
        return SignalLevel(raw)
    except ValueError:
        return None


def _parse_risk(raw: str | None) -> RiskLevel | None:
    if raw is None:
        return None
    try:
        return RiskLevel(raw)
    except ValueError:
        return None


def filter_stocks(
    stocks: Sequence[StockListItem],
    *,
    min_signal: SignalLevel | None = None,
    max_risk: RiskLevel | None = None,
    sector: str | None = None,
    min_confidence: float | None = None,
    limit: int | None = None,
) -> list[StockListItem]:
    """
    Pure filter and sort function for NIFTY 50 stock items.

    - ``min_signal`` enforces ``SELL < HOLD < BUY`` (items without a valid signal are excluded).
    - ``max_risk`` enforces ``Low < Medium < High``; items with ``'Unknown'`` or null
      risk are excluded whenever ``max_risk`` is specified.
    - ``sector`` filters case-insensitively against ``NIFTY_50_SECTORS``.
    - ``min_confidence`` excludes items with null or lower confidence.
    - Results are sorted by ``confidence`` descending (nulls last, tie-break by symbol)
      and optionally truncated to ``limit``.
    """
    canonical_sector = validate_sector(sector)
    matched: list[StockListItem] = []

    for item in stocks:
        if min_signal is not None:
            sig = _parse_signal(item.signal)
            if sig is None or sig.rank < min_signal.rank:
                continue

        if max_risk is not None:
            # 'Unknown' and None fail _parse_risk and are excluded whenever max_risk is set.
            risk = _parse_risk(item.risk_rating)
            if risk is None or risk.rank > max_risk.rank:
                continue

        if canonical_sector is not None:
            if (item.sector or "").strip().lower() != canonical_sector.lower():
                continue

        if min_confidence is not None:
            if item.confidence is None or item.confidence < min_confidence:
                continue

        matched.append(item)

    matched.sort(
        key=lambda item: (
            -item.confidence if item.confidence is not None else float("inf"),
            item.symbol,
        )
    )
    if limit is not None:
        return matched[:limit]
    return matched


class ScreenerService:
    """Service orchestrating bulk stock loading and pure screener filtering."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def screen(
        self,
        *,
        min_signal: SignalLevel | None = None,
        max_risk: RiskLevel | None = None,
        sector: str | None = None,
        min_confidence: float | None = None,
        limit: int | None = None,
    ) -> ScreenerResponse:
        """Load bulk stock snapshots via ``StockService.list_stocks`` and filter them."""
        canonical_sector = validate_sector(sector)
        universe = StockService(self._store).list_stocks().stocks
        filtered = filter_stocks(
            universe,
            min_signal=min_signal,
            max_risk=max_risk,
            sector=canonical_sector,
            min_confidence=min_confidence,
            limit=limit,
        )
        return ScreenerResponse(
            filters=ScreenerFilters(
                min_signal=min_signal,
                max_risk=max_risk,
                sector=canonical_sector,
                min_confidence=min_confidence,
                limit=limit,
            ),
            count=len(filtered),
            stocks=filtered,
            disclaimer=SEBI_DISCLAIMER,
        )
