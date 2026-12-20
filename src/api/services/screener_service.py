"""
src/api/services/screener_service.py

Pure filtering and sentiment-trend logic plus service wrapper for
``GET /api/v1/screener`` and ``GET /api/v1/screener/universe``.
Reuses the bulk loader from ``StockService.list_stocks()``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config.settings import SEBI_DISCLAIMER
from src.api.schemas import (
    RiskLevel,
    ScreenerFilters,
    ScreenerResponse,
    ScreenerUniverseItem,
    ScreenerUniverseResponse,
    SentimentTrend,
    SignalLevel,
    StockListItem,
    clean_str,
    coerce_optional_date,
    coerce_optional_float,
    validate_sector,
)
from src.api.services.stock_service import StockService
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
SENTIMENT_WINDOW_DAYS = 7
SENTIMENT_TREND_THRESHOLD = 0.05
_TREND_EPS = 1e-9
UNIVERSE_CACHE_KEY = "screener:universe"
UNIVERSE_CACHE_TTL_SECONDS = 120


def _weighted_sentiment_mean(
    rows: pd.DataFrame,
) -> tuple[float | None, int | None]:
    """
    Compute ``(n_articles-weighted mean finbert_score, total n_articles)``.
    Returns ``(None, None)`` when no rows have finite score and ``n_articles > 0``.
    """
    if rows is None or rows.empty:
        return None, None

    weighted_sum = 0.0
    total_articles = 0
    for row in rows.to_dict(orient="records"):
        score = coerce_optional_float(row.get("finbert_score"))
        n_raw = coerce_optional_float(row.get("n_articles"))
        if score is None or n_raw is None or not math.isfinite(n_raw) or n_raw <= 0:
            continue
        count = int(n_raw)
        if count <= 0:
            continue
        weighted_sum += score * count
        total_articles += count

    if total_articles <= 0:
        return None, None
    return weighted_sum / total_articles, total_articles


def sentiment_trend(
    df: pd.DataFrame | None,
    today: date,
) -> tuple[float | None, SentimentTrend | None, int | None]:
    """
    Pure helper computing ``(sentiment_score_7d, trend, n_articles_7d)`` from a
    single stock's ``daily_sentiment`` rows relative to ``today``:

    - Current window: ``[today - 6 days, today]`` (7 calendar days, inclusive).
    - Previous window: ``[today - 13 days, today - 7 days]`` (7 calendar days, inclusive).
    - Window means are weighted by ``n_articles``.
    - ``trend`` is ``"improving"`` if ``curr - prev >= 0.05``, ``"deteriorating"``
      if ``curr - prev <= -0.05``, else ``"flat"``; ``None`` when either window has
      no articles (never fabricates ``0`` or ``"flat"``).
    """
    if df is None or df.empty or "trade_date" not in df.columns:
        return None, None, None
    if "finbert_score" not in df.columns or "n_articles" not in df.columns:
        return None, None, None

    work = df[["trade_date", "finbert_score", "n_articles"]].copy()
    work["_date"] = work["trade_date"].apply(coerce_optional_date)
    work = work.dropna(subset=["_date"])
    if work.empty:
        return None, None, None

    curr_start = today - timedelta(days=SENTIMENT_WINDOW_DAYS - 1)
    prev_start = today - timedelta(days=SENTIMENT_WINDOW_DAYS * 2 - 1)
    prev_end = today - timedelta(days=SENTIMENT_WINDOW_DAYS)

    curr_df = work[(work["_date"] >= curr_start) & (work["_date"] <= today)]
    prev_df = work[(work["_date"] >= prev_start) & (work["_date"] <= prev_end)]

    curr_mean, curr_articles = _weighted_sentiment_mean(curr_df)
    prev_mean, _prev_articles = _weighted_sentiment_mean(prev_df)

    score_7d = round(curr_mean, 4) if curr_mean is not None else None
    trend: SentimentTrend | None = None
    if curr_mean is not None and prev_mean is not None:
        diff = curr_mean - prev_mean
        if diff >= SENTIMENT_TREND_THRESHOLD - _TREND_EPS:
            trend = "improving"
        elif diff <= -SENTIMENT_TREND_THRESHOLD + _TREND_EPS:
            trend = "deteriorating"
        else:
            trend = "flat"

    return score_7d, trend, curr_articles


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

    def get_universe(
        self,
        *,
        redis_client: Any = None,
        reference_date: date | None = None,
    ) -> ScreenerUniverseResponse:
        """
        Return all 50 NIFTY 50 stocks enriched with fundamentals and 7-day
        article-weighted FinBERT sentiment trend, cached in Redis for 120 s.
        Uses bulk store queries only (no per-symbol N+1 queries).
        """
        if redis_client is not None:
            try:
                cached = redis_client.get(UNIVERSE_CACHE_KEY)
                if cached:
                    payload = json.loads(cached)
                    return ScreenerUniverseResponse.model_validate(payload)
            except Exception as exc:
                logger.warning(
                    "get_universe: Redis read failed for %s — %s",
                    UNIVERSE_CACHE_KEY,
                    exc,
                )

        ref_date = reference_date or datetime.now(IST).date()
        base_stocks = StockService(self._store).list_stocks(reference_date=ref_date).stocks

        fund_df = self._store.get_fundamentals(None)
        fund_by_sym: dict[str, dict[str, Any]] = {}
        if fund_df is not None and not fund_df.empty:
            for row in fund_df.to_dict(orient="records"):
                sym = clean_str(row.get("symbol"))
                if sym:
                    fund_by_sym[sym.upper().removesuffix(".NS")] = row

        sent_start = ref_date - timedelta(days=SENTIMENT_WINDOW_DAYS * 2 - 1)
        sent_df = self._store.get_daily_sentiment(None, start=sent_start, end=ref_date)
        sent_by_sym: dict[str, pd.DataFrame] = {}
        if sent_df is not None and not sent_df.empty and "symbol" in sent_df.columns:
            norm_sent = sent_df.copy()
            norm_sent["_sym"] = (
                norm_sent["symbol"].astype(str).str.strip().str.upper().str.removesuffix(".NS")
            )
            for sym, group in norm_sent.groupby("_sym"):
                sent_by_sym[str(sym)] = group

        items: list[ScreenerUniverseItem] = []
        as_of_dates: list[date] = []
        for base in base_stocks:
            if base.as_of is not None:
                as_of_dates.append(base.as_of)

            fund_row = fund_by_sym.get(base.symbol, {})
            sym_sent_df = sent_by_sym.get(base.symbol)
            score_7d, trend, n_articles_7d = sentiment_trend(sym_sent_df, ref_date)

            items.append(
                ScreenerUniverseItem(
                    symbol=base.symbol,
                    sector=base.sector,
                    close=base.close,
                    day_change_pct=base.day_change_pct,
                    market_cap=coerce_optional_float(fund_row.get("market_cap")),
                    pe_ratio=coerce_optional_float(fund_row.get("pe_ratio")),
                    signal=base.signal,
                    confidence=base.confidence,
                    risk_rating=base.risk_rating,
                    sentiment_score_7d=score_7d,
                    sentiment_trend=trend,
                    n_articles_7d=n_articles_7d,
                )
            )

        response = ScreenerUniverseResponse(
            as_of=max(as_of_dates) if as_of_dates else None,
            count=len(items),
            stocks=items,
            disclaimer=SEBI_DISCLAIMER,
        )

        if redis_client is not None:
            try:
                redis_client.set(
                    UNIVERSE_CACHE_KEY,
                    response.model_dump_json(),
                    ex=UNIVERSE_CACHE_TTL_SECONDS,
                )
            except Exception as exc:
                logger.warning(
                    "get_universe: Redis write failed for %s — %s",
                    UNIVERSE_CACHE_KEY,
                    exc,
                )

        return response
