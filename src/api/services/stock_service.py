"""
src/api/services/stock_service.py

Service layer for listing NIFTY 50 stocks, assembling per-stock profiles,
and ranking similar companies by 1-year daily-return correlation.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config.settings import (
    API_STALE_DAYS,
    NIFTY_50_SECTORS,
    NIFTY_50_TICKERS,
    SEBI_DISCLAIMER,
    SIGNAL_HORIZON_DAYS,
)
from src.api.schemas import (
    FundamentalsSummary,
    OHLCVBar,
    OHLCVInterval,
    SimilarStockItem,
    SimilarStocksResponse,
    StockListItem,
    StockListResponse,
    StockOHLCVResponse,
    StockProfileResponse,
    TechnicalsSummary,
    analysis_df_to_summary,
    coerce_optional_date,
    coerce_optional_datetime,
    coerce_optional_float,
)
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MAX_PROFILE_DAYS = 750
WEEK52_LOOKBACK_DAYS = 252
WEEK52_MIN_BARS = 60
SIMILAR_LOOKBACK_DAYS = 365
SIMILAR_MIN_OVERLAP_DAYS = 120
SIMILAR_SECTOR_BONUS = 0.15
SIMILAR_CACHE_TTL_SECONDS = 6 * 3600
MAX_SIMILAR_LIMIT = 20

_UNIVERSE_SYMBOLS: tuple[str, ...] = tuple(
    ticker.strip().upper().removesuffix(".NS") for ticker in NIFTY_50_TICKERS
)


def _clean_str(val: Any) -> str | None:
    if val is None or val is pd.NaT:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    return text if text else None


def _compute_week52_range(
    bars: list[OHLCVBar],
) -> tuple[float | None, float | None, float | None]:
    """
    Compute ``(week52_high, week52_low, week52_position)`` from daily OHLCV bars.
    Returns ``(None, None, None)`` when fewer than ``WEEK52_MIN_BARS`` bars exist.
    """
    if len(bars) < WEEK52_MIN_BARS:
        return None, None, None

    highs = [b.high for b in bars if b.high is not None and math.isfinite(b.high)]
    lows = [b.low for b in bars if b.low is not None and math.isfinite(b.low)]
    week52_high = max(highs) if highs else None
    week52_low = min(lows) if lows else None

    latest_close = next(
        (b.close for b in reversed(bars) if b.close is not None and math.isfinite(b.close)),
        None,
    )

    week52_position: float | None = None
    if (
        week52_high is not None
        and week52_low is not None
        and latest_close is not None
        and week52_high > week52_low
    ):
        pos = (latest_close - week52_low) / (week52_high - week52_low)
        week52_position = max(0.0, min(1.0, pos))

    return week52_high, week52_low, week52_position


def rank_similar(
    returns_df: pd.DataFrame,
    sector_map: dict[str, str],
    symbol: str,
    limit: int = 5,
    *,
    min_overlap: int = SIMILAR_MIN_OVERLAP_DAYS,
    sector_bonus: float = SIMILAR_SECTOR_BONUS,
) -> list[dict[str, Any]]:
    """
    Pure helper that ranks peer stocks by daily-return Pearson correlation
    (requiring at least ``min_overlap`` aligned non-null trading days) plus
    a ``sector_bonus`` for stocks in the same sector.

    Returns a list of ``{"symbol", "sector", "correlation"}`` dicts sorted by
    ``(correlation + bonus)`` descending, with raw Pearson correlation kept in
    ``[-1, 1]``. Never raises on missing/short/constant series.
    """
    if limit <= 0 or returns_df is None or returns_df.empty:
        return []

    clean_sym = symbol.strip().upper().removesuffix(".NS")
    col_map = {str(col).strip().upper().removesuffix(".NS"): col for col in returns_df.columns}
    if clean_sym not in col_map:
        return []

    target_raw = pd.to_numeric(returns_df[col_map[clean_sym]], errors="coerce")
    target = target_raw.replace([np.inf, -np.inf], np.nan)
    if int(target.notna().sum()) < min_overlap:
        return []

    target_sector = sector_map.get(clean_sym)
    scored: list[tuple[float, float, str, str | None]] = []

    for peer_sym, peer_col in col_map.items():
        if peer_sym == clean_sym:
            continue

        peer_raw = pd.to_numeric(returns_df[peer_col], errors="coerce")
        peer = peer_raw.replace([np.inf, -np.inf], np.nan)
        pair = pd.concat([target, peer], axis=1).dropna()
        if len(pair) < min_overlap:
            continue

        s_target = pair.iloc[:, 0]
        s_peer = pair.iloc[:, 1]
        if float(s_target.std()) == 0.0 or float(s_peer.std()) == 0.0:
            continue

        corr = float(s_target.corr(s_peer))
        if not math.isfinite(corr):
            continue

        peer_sector = sector_map.get(peer_sym)
        same_sector = bool(target_sector and peer_sector and target_sector == peer_sector)
        score = corr + (sector_bonus if same_sector else 0.0)
        scored.append((score, corr, peer_sym, peer_sector))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [
        {
            "symbol": peer_sym,
            "sector": peer_sector,
            "correlation": round(corr, 4),
        }
        for _score, corr, peer_sym, peer_sector in scored[:limit]
    ]


def _ohlcv_to_returns_matrix(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long OHLCV rows into an IST trade-date-aligned daily returns DataFrame."""
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame()
    if not {"symbol", "timestamp", "close"}.issubset(ohlcv_df.columns):
        return pd.DataFrame()

    df = ohlcv_df[["symbol", "timestamp", "close"]].copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper().str.removesuffix(".NS")
    df["trade_date"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.tz_convert(IST).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["symbol", "trade_date", "close"])
    if df.empty:
        return pd.DataFrame()

    df = df.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
    closes_wide = df.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    # Never forward-fill missing dates/holidays when computing daily returns.
    return closes_wide.pct_change(fill_method=None)


class StockService:
    """Read-only business logic for stock list, profile, and similar endpoints."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def list_stocks(self, reference_date: date | None = None) -> StockListResponse:
        """
        Return all configured NIFTY 50 symbols with latest close, 1-day % change,
        signal (at ``SIGNAL_HORIZON_DAYS``), confidence, risk rating, and staleness.
        Executes exactly 2 bulk store queries (no per-symbol N+1 queries).
        """
        ref_date = reference_date or datetime.now(IST).date()

        closes_df = self._store.get_latest_closes()
        signals_df = self._store.get_latest_signals(None)

        closes_by_sym: dict[str, dict[str, Any]] = {}
        if closes_df is not None and not closes_df.empty:
            for row in closes_df.to_dict(orient="records"):
                sym = _clean_str(row.get("symbol"))
                if sym:
                    closes_by_sym[sym.upper()] = row

        signals_by_sym: dict[str, dict[str, Any]] = {}
        if signals_df is not None and not signals_df.empty:
            df_sig = signals_df
            if "horizon_days" in df_sig.columns:
                df_sig = df_sig[df_sig["horizon_days"] == SIGNAL_HORIZON_DAYS]
            for row in df_sig.to_dict(orient="records"):
                sym = _clean_str(row.get("symbol"))
                if sym:
                    signals_by_sym[sym.upper()] = row

        items: list[StockListItem] = []
        for sym in _UNIVERSE_SYMBOLS:
            close_row = closes_by_sym.get(sym, {})
            sig_row = signals_by_sym.get(sym, {})

            latest_close = coerce_optional_float(close_row.get("close"))
            prev_close = coerce_optional_float(close_row.get("prev_close"))
            day_change_pct: float | None = None
            if latest_close is not None and prev_close is not None and prev_close != 0.0:
                day_change_pct = ((latest_close - prev_close) / prev_close) * 100.0

            close_date = coerce_optional_date(close_row.get("trade_date"))
            sig_date = coerce_optional_date(sig_row.get("trade_date"))
            available_dates = [d for d in (close_date, sig_date) if d is not None]
            as_of = max(available_dates) if available_dates else None
            is_stale = (
                any((ref_date - d).days > API_STALE_DAYS for d in available_dates)
                if available_dates
                else None
            )

            items.append(
                StockListItem(
                    symbol=sym,
                    sector=NIFTY_50_SECTORS.get(sym),
                    close=latest_close,
                    day_change_pct=day_change_pct,
                    signal=_clean_str(sig_row.get("signal")),
                    confidence=coerce_optional_float(sig_row.get("confidence")),
                    risk_rating=_clean_str(sig_row.get("risk_rating")),
                    as_of=as_of,
                    is_stale=is_stale,
                )
            )

        return StockListResponse(count=len(items), stocks=items)

    def _fetch_ohlcv_bars(self, clean_sym: str, days: int) -> list[OHLCVBar]:
        if days < 1 or days > MAX_PROFILE_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_PROFILE_DAYS}, got {days}")

        ohlcv_df = self._store.get_recent_ohlcv(clean_sym, days)
        ohlcv_bars: list[OHLCVBar] = []
        if ohlcv_df is not None and not ohlcv_df.empty:
            df_sorted = ohlcv_df.dropna(subset=["timestamp"]).sort_values("timestamp").tail(days)
            for row in df_sorted.to_dict(orient="records"):
                ts = coerce_optional_datetime(row.get("timestamp"))
                if ts is None:
                    continue
                ohlcv_bars.append(
                    OHLCVBar(
                        timestamp=ts,
                        open=coerce_optional_float(row.get("open")),
                        high=coerce_optional_float(row.get("high")),
                        low=coerce_optional_float(row.get("low")),
                        close=coerce_optional_float(row.get("close")),
                        volume=coerce_optional_float(row.get("volume")),
                        vwap=coerce_optional_float(row.get("vwap")),
                    )
                )
        return ohlcv_bars

    def get_ohlcv(
        self,
        symbol: str,
        *,
        days: int = 90,
        interval: OHLCVInterval = OHLCVInterval.DAILY,
    ) -> StockOHLCVResponse:
        """Return OHLCV price history bars for ``symbol`` at ``interval``."""
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        bars = self._fetch_ohlcv_bars(clean_sym, days)
        return StockOHLCVResponse(
            symbol=clean_sym,
            interval=interval,
            days=days,
            count=len(bars),
            bars=bars,
        )

    def get_profile(self, symbol: str, days: int = 90) -> StockProfileResponse:
        """
        Return OHLCV history (up to ``MAX_PROFILE_DAYS``), fundamentals (with
        52-week range derived from up to 252 daily bars), latest technicals,
        validated analysis (only if ``status == 'ok'``), and SEBI disclaimer.
        """
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        fetch_days = max(days, WEEK52_LOOKBACK_DAYS)
        all_bars = self._fetch_ohlcv_bars(clean_sym, fetch_days)
        ohlcv_bars = all_bars[-days:]
        week52_high, week52_low, week52_position = _compute_week52_range(
            all_bars[-WEEK52_LOOKBACK_DAYS:]
        )

        fundamentals: FundamentalsSummary | None = None
        fund_df = self._store.get_fundamentals(clean_sym)
        if fund_df is not None and not fund_df.empty:
            row = fund_df.iloc[0].to_dict()
            fundamentals = FundamentalsSummary(
                pe_ratio=coerce_optional_float(row.get("pe_ratio")),
                pb_ratio=coerce_optional_float(row.get("pb_ratio")),
                market_cap=coerce_optional_float(row.get("market_cap")),
                roe=coerce_optional_float(row.get("roe")),
                debt_equity=coerce_optional_float(row.get("debt_equity")),
                revenue_growth=coerce_optional_float(row.get("revenue_growth")),
                week52_high=week52_high,
                week52_low=week52_low,
                week52_position=week52_position,
                updated_at=coerce_optional_datetime(row.get("updated_at")),
            )
        elif week52_high is not None or week52_low is not None:
            fundamentals = FundamentalsSummary(
                week52_high=week52_high,
                week52_low=week52_low,
                week52_position=week52_position,
            )

        technicals: TechnicalsSummary | None = None
        ind_df = self._store.get_latest_indicators(clean_sym)
        if ind_df is not None and not ind_df.empty:
            row = ind_df.iloc[0].to_dict()
            technicals = TechnicalsSummary(
                timestamp=coerce_optional_datetime(row.get("timestamp")),
                sma_20=coerce_optional_float(row.get("sma_20")),
                sma_50=coerce_optional_float(row.get("sma_50")),
                sma_200=coerce_optional_float(row.get("sma_200")),
                rsi_14=coerce_optional_float(row.get("rsi_14")),
                macd=coerce_optional_float(row.get("macd")),
                macd_signal=coerce_optional_float(row.get("macd_signal")),
                macd_hist=coerce_optional_float(row.get("macd_hist")),
                bb_upper=coerce_optional_float(row.get("bb_upper")),
                bb_middle=coerce_optional_float(row.get("bb_middle")),
                bb_lower=coerce_optional_float(row.get("bb_lower")),
            )

        analysis = analysis_df_to_summary(self._store.get_latest_ok_analysis(clean_sym))

        return StockProfileResponse(
            symbol=clean_sym,
            sector=NIFTY_50_SECTORS.get(clean_sym),
            ohlcv=ohlcv_bars,
            fundamentals=fundamentals,
            technicals=technicals,
            analysis=analysis,
            disclaimer=SEBI_DISCLAIMER,
        )

    def get_similar(
        self,
        symbol: str,
        *,
        limit: int = 5,
        redis_client: Any = None,
        reference_datetime: datetime | None = None,
    ) -> SimilarStocksResponse:
        """
        Return peer stocks ranked by 1-year daily-return correlation (>= 120
        overlapping days) with a +0.15 same-sector bonus, cached in Redis for 6 h.
        """
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        cache_key = f"similar:{clean_sym}:{limit}"

        if redis_client is not None:
            try:
                cached = redis_client.get(cache_key)
                if cached:
                    payload = json.loads(cached)
                    return SimilarStocksResponse.model_validate(payload)
            except Exception as exc:
                logger.warning("get_similar: Redis read failed for %s — %s", cache_key, exc)

        ref_dt = reference_datetime or datetime.now(IST)
        start_dt = ref_dt - timedelta(days=SIMILAR_LOOKBACK_DAYS)
        ohlcv_df = self._store.get_ohlcv(list(_UNIVERSE_SYMBOLS), start=start_dt)
        returns_df = _ohlcv_to_returns_matrix(ohlcv_df)
        ranked = rank_similar(
            returns_df,
            NIFTY_50_SECTORS,
            clean_sym,
            limit=limit,
        )

        items: list[SimilarStockItem] = []
        if ranked:
            peer_syms = [entry["symbol"] for entry in ranked]
            closes_df = self._store.get_latest_closes(peer_syms)
            signals_df = self._store.get_latest_signals(None)

            closes_by_sym: dict[str, dict[str, Any]] = {}
            if closes_df is not None and not closes_df.empty:
                for row in closes_df.to_dict(orient="records"):
                    sym = _clean_str(row.get("symbol"))
                    if sym:
                        closes_by_sym[sym.upper()] = row

            signals_by_sym: dict[str, dict[str, Any]] = {}
            if signals_df is not None and not signals_df.empty:
                df_sig = signals_df
                if "horizon_days" in df_sig.columns:
                    df_sig = df_sig[df_sig["horizon_days"] == SIGNAL_HORIZON_DAYS]
                for row in df_sig.to_dict(orient="records"):
                    sym = _clean_str(row.get("symbol"))
                    if sym:
                        signals_by_sym[sym.upper()] = row

            for entry in ranked:
                peer_sym = entry["symbol"]
                close_row = closes_by_sym.get(peer_sym, {})
                sig_row = signals_by_sym.get(peer_sym, {})

                latest_close = coerce_optional_float(close_row.get("close"))
                prev_close = coerce_optional_float(close_row.get("prev_close"))
                day_change_pct: float | None = None
                if latest_close is not None and prev_close is not None and prev_close != 0.0:
                    day_change_pct = ((latest_close - prev_close) / prev_close) * 100.0

                items.append(
                    SimilarStockItem(
                        symbol=peer_sym,
                        sector=entry["sector"],
                        correlation=entry["correlation"],
                        close=latest_close,
                        day_change_pct=day_change_pct,
                        signal=_clean_str(sig_row.get("signal")),
                    )
                )

        response = SimilarStocksResponse(
            symbol=clean_sym,
            count=len(items),
            similar=items,
        )

        if redis_client is not None and items:
            try:
                redis_client.setex(
                    cache_key,
                    SIMILAR_CACHE_TTL_SECONDS,
                    response.model_dump_json(),
                )
            except Exception as exc:
                logger.warning("get_similar: Redis write failed for %s — %s", cache_key, exc)

        return response
