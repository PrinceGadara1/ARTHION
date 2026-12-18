"""
src/api/services/stock_service.py

Service layer for listing NIFTY 50 stocks and assembling per-stock profiles
from pre-computed DataStore read-only getters.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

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

IST = ZoneInfo("Asia/Kolkata")
MAX_PROFILE_DAYS = 750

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


class StockService:
    """Read-only business logic for stock list and profile endpoints."""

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
        Return OHLCV history (up to ``MAX_PROFILE_DAYS``), fundamentals,
        latest technicals, validated analysis (only if ``status == 'ok'``),
        and SEBI disclaimer for a validated symbol.
        """
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        ohlcv_bars = self._fetch_ohlcv_bars(clean_sym, days)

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
                updated_at=coerce_optional_datetime(row.get("updated_at")),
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
