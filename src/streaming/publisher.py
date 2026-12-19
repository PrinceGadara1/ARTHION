"""
src/streaming/publisher.py

Polls live prices from a PriceSource and publishes them to Redis pub/sub
channels ``prices:{SYMBOL}`` while refreshing ``price:{SYMBOL}`` (60s TTL).
Runs as a separate process from FastAPI (`python main.py stream-prices`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, time as dtime, timezone
import json
import math
import signal
import threading
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from config.settings import INDEX_TICKERS, NIFTY_50_TICKERS, PRICE_TTL_SECONDS, STREAM_POLL_SECONDS
from src.database import redis_cache
from src.utils.calendar import is_nse_trading_day
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = dtime(9, 15)
NSE_CLOSE_TIME = dtime(15, 30)
CHANNEL_PREFIX = "prices:"
PRICE_KEY_PREFIX = "price:"


class PriceSource(Protocol):
    """Strategy interface returning ``{bare_symbol: {'price': float, 'ts': str}}``."""

    def fetch(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        ...


def _bare_symbol(symbol: str) -> str:
    return str(symbol).strip().upper().removesuffix(".NS")


def _valid_price(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def is_nse_market_open(
    now: datetime | None = None,
    *,
    holidays: Iterable[str] | None = None,
) -> bool:
    """Return True if *now* falls within 09:15–15:30 IST on an NSE trading day."""
    current = now if now is not None else datetime.now(IST)
    if current.tzinfo is None:
        dt_ist = current.replace(tzinfo=IST)
    else:
        dt_ist = current.astimezone(IST)
    if not is_nse_trading_day(dt_ist.date().isoformat(), holidays=holidays):
        return False
    return NSE_OPEN_TIME <= dt_ist.time() <= NSE_CLOSE_TIME


def _extract_last_close(frame: pd.DataFrame) -> tuple[float, str] | None:
    if frame is None or frame.empty or "Close" not in frame.columns:
        return None
    closes = frame["Close"].dropna()
    if closes.empty:
        return None
    price = _valid_price(closes.iloc[-1])
    if price is None:
        return None
    idx_ts = closes.index[-1]
    if isinstance(idx_ts, pd.Timestamp):
        dt = idx_ts.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts_str = dt.astimezone(timezone.utc).isoformat()
    else:
        ts_str = datetime.now(timezone.utc).isoformat()
    return price, ts_str


class YFinanceSource:
    """Batched yfinance 1-minute quote fetcher with fast_info fallback."""

    def fetch(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        import yfinance as yf

        bare_list = [_bare_symbol(s) for s in symbols if str(s).strip()]
        if not bare_list:
            return {}
        yf_tickers = [f"{sym}.NS" for sym in bare_list]
        ticker_to_bare = dict(zip(yf_tickers, bare_list))
        quotes: dict[str, dict[str, Any]] = {}

        data = yf.download(
            tickers=yf_tickers,
            period="1d",
            interval="1m",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )

        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                available = set(data.columns.get_level_values(0))
                for yf_sym, bare in ticker_to_bare.items():
                    if yf_sym not in available:
                        continue
                    extracted = _extract_last_close(data[yf_sym])
                    if extracted is not None:
                        quotes[bare] = {"price": extracted[0], "ts": extracted[1]}
            elif len(yf_tickers) == 1:
                extracted = _extract_last_close(data)
                if extracted is not None:
                    quotes[bare_list[0]] = {"price": extracted[0], "ts": extracted[1]}

        # Fall back to fast_info only for symbols missing from the batched 1m frame
        # (e.g. demo runs outside NSE market hours).
        missing = [yf_sym for yf_sym, bare in ticker_to_bare.items() if bare not in quotes]
        if missing:
            now_iso = datetime.now(timezone.utc).isoformat()
            for yf_sym in missing:
                try:
                    info = yf.Ticker(yf_sym).fast_info
                    raw_price = info.get("lastPrice") or info.get("last_price")
                    price = _valid_price(raw_price)
                    if price is not None:
                        quotes[ticker_to_bare[yf_sym]] = {"price": price, "ts": now_iso}
                except Exception as exc:
                    logger.debug("fast_info fallback failed for %s: %s", yf_sym, exc)

        return quotes


class YFinanceIndexSource:
    """Small yfinance fetcher for benchmark indices (NIFTY50, SENSEX). Never raises."""

    def __init__(self, tickers: dict[str, str] | None = None) -> None:
        self._tickers = dict(INDEX_TICKERS if tickers is None else tickers)

    def fetch(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        import yfinance as yf

        items = [
            (_bare_symbol(sym), self._tickers[_bare_symbol(sym)])
            for sym in symbols
            if _bare_symbol(sym) in self._tickers
        ]
        if not items:
            return {}

        quotes: dict[str, dict[str, Any]] = {}
        now_iso = datetime.now(timezone.utc).isoformat()
        for sym, yf_ticker in items:
            try:
                hist = yf.Ticker(yf_ticker).history(period="1d", interval="1m", auto_adjust=False)
                extracted = _extract_last_close(hist)
                if extracted is not None:
                    quotes[sym] = {"price": extracted[0], "ts": extracted[1]}
                    continue
                info = yf.Ticker(yf_ticker).fast_info
                raw_price = info.get("lastPrice") or info.get("last_price")
                price = _valid_price(raw_price)
                if price is not None:
                    quotes[sym] = {"price": price, "ts": now_iso}
            except Exception as exc:
                logger.warning("Index fetch failed for %s (%s): %s", sym, yf_ticker, exc)
        return quotes


def _collect_valid_quotes(
    raw_quotes: dict[str, dict[str, Any]] | None,
    fallback_ts: str,
) -> tuple[list[tuple[str, float, str]], int]:
    valid_items: list[tuple[str, float, str]] = []
    dropped = 0
    if not raw_quotes:
        return valid_items, dropped
    for raw_sym, quote in raw_quotes.items():
        if not isinstance(quote, dict):
            dropped += 1
            continue
        price = _valid_price(quote.get("price"))
        if price is None:
            dropped += 1
            continue
        sym = _bare_symbol(raw_sym)
        if not sym:
            dropped += 1
            continue
        ts_val = quote.get("ts")
        ts_str = str(ts_val) if ts_val else fallback_ts
        valid_items.append((sym, price, ts_str))
    return valid_items, dropped


def publish_once(
    source: PriceSource,
    redis_client: Any,
    symbols: Sequence[str],
    *,
    index_source: PriceSource | None = None,
    index_symbols: Sequence[str] | None = None,
) -> int:
    """
    Fetch quotes for *symbols* (and optional benchmark indices via *index_source*),
    drop invalid/NaN prices, and in one Redis pipeline PUBLISH ``prices:{SYMBOL}``
    JSON payloads and SET ``price:{SYMBOL}`` (60s TTL).
    Never raises: logs errors and returns 0 when nothing can be published.
    A failing *index_source* never blocks stock publishing (and vice versa).
    """
    fallback_ts = datetime.now(timezone.utc).isoformat()
    valid_items: list[tuple[str, float, str]] = []
    dropped = 0

    try:
        raw_quotes = source.fetch(symbols)
        items, d = _collect_valid_quotes(raw_quotes, fallback_ts)
        valid_items.extend(items)
        dropped += d
    except Exception as exc:
        logger.warning("Price fetch failed (continuing): %s", exc)

    if index_source is not None:
        active_indices = list(index_symbols) if index_symbols is not None else list(INDEX_TICKERS)
        try:
            raw_idx_quotes = index_source.fetch(active_indices)
            idx_items, idx_d = _collect_valid_quotes(raw_idx_quotes, fallback_ts)
            valid_items.extend(idx_items)
            dropped += idx_d
        except Exception as exc:
            logger.warning("Index fetch failed (continuing): %s", exc)

    if not valid_items:
        logger.info("publish_once: no valid quotes after filtering (dropped=%d)", dropped)
        return 0

    try:
        pipe = redis_client.pipeline(transaction=False)
        for sym, price, ts_str in valid_items:
            payload = json.dumps({"symbol": sym, "price": price, "ts": ts_str})
            pipe.publish(f"{CHANNEL_PREFIX}{sym}", payload)
            pipe.set(f"{PRICE_KEY_PREFIX}{sym}", str(price), ex=PRICE_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:
        logger.warning("Redis publish pipeline failed (continuing): %s", exc)
        return 0

    logger.info("publish_once: published=%d dropped=%d", len(valid_items), dropped)
    return len(valid_items)


def run(
    *,
    source: PriceSource | None = None,
    index_source: PriceSource | None = None,
    redis_client: Any | None = None,
    symbols: Sequence[str] | None = None,
    index_symbols: Sequence[str] | None = None,
    interval_s: float = STREAM_POLL_SECONDS,
    market_hours_only: bool = True,
    once: bool = False,
    max_cycles: int | None = None,
    clock: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """
    Poll *source* (and *index_source*) every *interval_s* seconds and publish ticks to Redis.
    Sleeps without fetching outside NSE hours when *market_hours_only* is True.
    Stops gracefully on SIGINT/SIGTERM (when running in the main thread).
    """
    active_source = source if source is not None else YFinanceSource()
    active_index_source = (
        index_source
        if index_source is not None
        else (YFinanceIndexSource() if source is None else None)
    )
    active_redis = redis_client if redis_client is not None else redis_cache.get_client()
    active_symbols = list(symbols) if symbols is not None else list(NIFTY_50_TICKERS)
    active_index_symbols = list(index_symbols) if index_symbols is not None else list(INDEX_TICKERS)
    active_clock = clock or (lambda: datetime.now(IST))
    stopper = stop_event if stop_event is not None else threading.Event()

    prev_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _handle_stop(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d — stopping price publisher gracefully", signum)
            stopper.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)

    total_published = 0
    cycles = 0
    try:
        while not stopper.is_set():
            cycles += 1
            if market_hours_only and not is_nse_market_open(active_clock()):
                logger.info("Outside NSE market hours (09:15–15:30 IST); skipping fetch")
            else:
                total_published += publish_once(
                    active_source,
                    active_redis,
                    active_symbols,
                    index_source=active_index_source,
                    index_symbols=active_index_symbols,
                )

            if once or (max_cycles is not None and cycles >= max_cycles):
                break

            if sleep_fn is not None:
                sleep_fn(interval_s)
            else:
                stopper.wait(timeout=interval_s)
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)

    logger.info("Price publisher stopped (cycles=%d total_published=%d)", cycles, total_published)
    return total_published
