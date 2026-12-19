"""
src/api/services/market_service.py

Service layer for the public ``GET /api/v1/market/overview`` endpoint.
Aggregates breadth, top gainers/losers, market-cap- or equal-weighted sector
performance, and cached daily benchmark index quotes.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from config.settings import (
    INDEX_DAILY_CACHE_TTL,
    MARKET_OVERVIEW_CACHE_TTL,
    NIFTY_INDEX_TICKER,
    SEBI_DISCLAIMER,
    SENSEX_INDEX_TICKER,
)
from src.api.schemas import (
    MarketBreadth,
    MarketIndexQuote,
    MarketMover,
    MarketOverviewResponse,
    SectorPerformance,
    StockListItem,
)
from src.api.services.stock_service import StockService
from src.database import redis_cache
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")

OVERVIEW_CACHE_KEY = "market:overview"
INDEX_CACHE_KEY_PREFIX = "index_daily:"
TOP_MOVERS_LIMIT = 5

INDEX_DEFINITIONS: tuple[tuple[str, str, str], ...] = (
    ("NIFTY50", NIFTY_INDEX_TICKER, "NIFTY 50"),
    ("SENSEX", SENSEX_INDEX_TICKER, "SENSEX"),
)


class IndexQuoteSource(Protocol):
    """Protocol for fetching daily benchmark index quotes."""

    def get_daily_quote(self, symbol: str, yf_ticker: str, name: str) -> MarketIndexQuote | None:
        """Return a daily quote computed from the last two closes, or None on failure."""


class YFinanceIndexQuoteSource:
    """Default ``IndexQuoteSource`` backed by yfinance daily history (last two closes)."""

    def get_daily_quote(self, symbol: str, yf_ticker: str, name: str) -> MarketIndexQuote | None:
        try:
            import yfinance as yf  # lazy import so startup/tests avoid network/heavy import

            hist = yf.Ticker(yf_ticker).history(period="10d", interval="1d", auto_adjust=False)
            if hist is None or hist.empty or "Close" not in hist.columns:
                logger.warning("No daily history returned by yfinance for %s (%s)", symbol, yf_ticker)
                return None

            closes = hist["Close"].dropna()
            if len(closes) < 2:
                logger.warning("Fewer than 2 daily closes for %s (%s)", symbol, yf_ticker)
                return None

            prev_close = float(closes.iloc[-2])
            price = float(closes.iloc[-1])
            if not (math.isfinite(prev_close) and math.isfinite(price)) or prev_close == 0.0:
                return None

            change = price - prev_close
            change_pct = (change / prev_close) * 100.0

            raw_ts = closes.index[-1]
            if isinstance(raw_ts, datetime):
                ts_str = (
                    raw_ts.astimezone(IST).isoformat()
                    if raw_ts.tzinfo is not None
                    else raw_ts.isoformat()
                )
            elif hasattr(raw_ts, "to_pydatetime"):
                dt_val = raw_ts.to_pydatetime()
                ts_str = (
                    dt_val.astimezone(IST).isoformat()
                    if dt_val.tzinfo is not None
                    else dt_val.isoformat()
                )
            else:
                ts_str = str(raw_ts)

            return MarketIndexQuote(
                symbol=symbol,
                name=name,
                price=price,
                prev_close=prev_close,
                change=change,
                change_pct=change_pct,
                ts=ts_str,
                source="daily",
            )
        except Exception as exc:
            logger.warning("Failed fetching daily index quote for %s (%s): %s", symbol, yf_ticker, exc)
            return None


class MarketService:
    """Read-only aggregation service powering the Markets overview page."""

    def __init__(
        self,
        store: DataStore,
        *,
        redis_client: Any | None = None,
        index_source: IndexQuoteSource | None = None,
    ) -> None:
        self._store = store
        self._redis = redis_client
        self._index_source = index_source or YFinanceIndexQuoteSource()

    def _get_redis(self) -> Any:
        return self._redis if self._redis is not None else redis_cache.get_client()

    def _cache_get_json(self, key: str) -> dict[str, Any] | None:
        try:
            raw = self._get_redis().get(key)
            if not raw:
                return None
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Redis cache GET failed for %s: %s", key, exc)
            return None

    def _cache_set_json(self, key: str, payload: dict[str, Any], ttl: int) -> None:
        try:
            self._get_redis().set(key, json.dumps(payload), ex=ttl)
        except Exception as exc:
            logger.warning("Redis cache SET failed for %s: %s", key, exc)

    def _fetch_indices(self) -> list[MarketIndexQuote]:
        quotes: list[MarketIndexQuote] = []
        for symbol, yf_ticker, name in INDEX_DEFINITIONS:
            cache_key = f"{INDEX_CACHE_KEY_PREFIX}{symbol}"
            cached = self._cache_get_json(cache_key)
            if cached is not None:
                try:
                    quotes.append(MarketIndexQuote.model_validate(cached))
                    continue
                except Exception as exc:
                    logger.warning("Invalid cached index quote for %s: %s", cache_key, exc)

            try:
                quote = self._index_source.get_daily_quote(symbol, yf_ticker, name)
            except Exception as exc:
                logger.warning("IndexQuoteSource raised for %s (%s): %s", symbol, yf_ticker, exc)
                quote = None

            if quote is not None:
                self._cache_set_json(cache_key, quote.model_dump(mode="json"), INDEX_DAILY_CACHE_TTL)
                quotes.append(quote)
        return quotes

    @staticmethod
    def _to_mover(item: StockListItem) -> MarketMover:
        assert item.day_change_pct is not None
        return MarketMover(
            symbol=item.symbol,
            sector=item.sector,
            close=item.close,
            day_change_pct=item.day_change_pct,
        )

    def _compute_sectors(
        self,
        counted: list[StockListItem],
        market_caps: dict[str, float],
    ) -> list[SectorPerformance]:
        by_sector: dict[str, list[StockListItem]] = defaultdict(list)
        for item in counted:
            if item.sector:
                by_sector[item.sector].append(item)

        sectors: list[SectorPerformance] = []
        for sector_name, rows in by_sector.items():
            count = len(rows)
            advancers = sum(1 for r in rows if r.day_change_pct is not None and r.day_change_pct > 0)
            decliners = sum(1 for r in rows if r.day_change_pct is not None and r.day_change_pct < 0)

            caps: list[float | None] = [market_caps.get(r.symbol.upper()) for r in rows]
            if all(c is not None and math.isfinite(c) and c > 0.0 for c in caps):
                valid_caps = [float(c) for c in caps if c is not None]
                total_cap = sum(valid_caps)
                change_pct = (
                    sum((r.day_change_pct or 0.0) * c for r, c in zip(rows, valid_caps)) / total_cap
                )
                weighting = "market_cap"
            else:
                change_pct = sum(r.day_change_pct or 0.0 for r in rows) / count
                weighting = "equal"

            sectors.append(
                SectorPerformance(
                    sector=sector_name,
                    change_pct=change_pct,
                    advancers=advancers,
                    decliners=decliners,
                    count=count,
                    weighting=weighting,
                )
            )

        sectors.sort(key=lambda s: (-s.change_pct, s.sector))
        return sectors

    def get_overview(self, reference_date: date | None = None) -> MarketOverviewResponse:
        """
        Return the assembled market overview snapshot (cached in Redis for
        ``MARKET_OVERVIEW_CACHE_TTL`` seconds). Rows with ``day_change_pct is None``
        are excluded from every calculation.
        """
        cached = self._cache_get_json(OVERVIEW_CACHE_KEY)
        if cached is not None:
            try:
                return MarketOverviewResponse.model_validate(cached)
            except Exception as exc:
                logger.warning("Invalid cached market overview payload: %s", exc)

        stock_list = StockService(self._store).list_stocks(reference_date=reference_date)
        counted = [
            item
            for item in stock_list.stocks
            if item.day_change_pct is not None and math.isfinite(item.day_change_pct)
        ]

        as_of_dates = [item.as_of for item in counted if item.as_of is not None]
        as_of = max(as_of_dates) if as_of_dates else None
        stale_flags = [item.is_stale for item in counted if item.is_stale is not None]
        is_stale = any(stale_flags) if stale_flags else None

        breadth = MarketBreadth(
            advancers=sum(1 for item in counted if item.day_change_pct is not None and item.day_change_pct > 0),
            decliners=sum(1 for item in counted if item.day_change_pct is not None and item.day_change_pct < 0),
            unchanged=sum(1 for item in counted if item.day_change_pct == 0),
        )

        gainers = [
            self._to_mover(item)
            for item in sorted(
                counted,
                key=lambda s: (-(s.day_change_pct if s.day_change_pct is not None else 0.0), s.symbol),
            )[:TOP_MOVERS_LIMIT]
        ]
        losers = [
            self._to_mover(item)
            for item in sorted(
                counted,
                key=lambda s: (s.day_change_pct if s.day_change_pct is not None else 0.0, s.symbol),
            )[:TOP_MOVERS_LIMIT]
        ]

        raw_caps = self._store.get_latest_market_caps() if counted else {}
        market_caps: dict[str, float] = {
            str(sym).strip().upper(): float(cap)
            for sym, cap in (raw_caps or {}).items()
            if cap is not None and math.isfinite(float(cap)) and float(cap) > 0.0
        }
        sectors = self._compute_sectors(counted, market_caps)
        indices = self._fetch_indices()

        response = MarketOverviewResponse(
            as_of=as_of,
            is_stale=is_stale,
            breadth=breadth,
            gainers=gainers,
            losers=losers,
            sectors=sectors,
            indices=indices,
            disclaimer=SEBI_DISCLAIMER,
        )
        self._cache_set_json(OVERVIEW_CACHE_KEY, response.model_dump(mode="json"), MARKET_OVERVIEW_CACHE_TTL)
        return response
