"""
src/streaming/hub.py

In-memory WebSocket fan-out hub backed by one shared async Redis pub/sub
listener (``psubscribe prices:*``) with capped reconnect backoff (1s -> 30s).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
import contextlib
import json
from typing import Any

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

CHANNEL_PATTERN = "prices:*"
CHANNEL_PREFIX = "prices:"
_BACKOFF_INITIAL_S = 1.0
_BACKOFF_MAX_S = 30.0


def _default_async_redis() -> Any:
    import redis.asyncio as aioredis

    return aioredis.Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        db=settings.REDIS_DB,
        password=settings.REDIS_PASSWORD or None,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=None,
    )


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _norm_symbol(symbol: str) -> str:
    return str(symbol).strip().upper().removesuffix(".NS")


class PriceHub:
    """
    Manages WebSocket subscriptions ``{symbol: set[WebSocket]}`` and fans out
    messages from a single shared async Redis pub/sub listener.
    """

    def __init__(
        self,
        *,
        async_redis_factory: Callable[[], Any] | None = None,
        max_connections: int | None = None,
        max_symbols_per_client: int | None = None,
    ) -> None:
        self._async_redis_factory = async_redis_factory or _default_async_redis
        self._max_connections = (
            max_connections if max_connections is not None else settings.WS_MAX_CONNECTIONS
        )
        self._max_symbols_per_client = (
            max_symbols_per_client
            if max_symbols_per_client is not None
            else settings.WS_MAX_SYMBOLS_PER_CLIENT
        )
        self._clients: set[Any] = set()
        self._client_symbols: dict[Any, set[str]] = {}
        self._subscribers: dict[str, set[Any]] = {}
        self._stop_event: asyncio.Event | None = None
        self._listener_task: asyncio.Task[None] | None = None

    @property
    def connection_count(self) -> int:
        return len(self._clients)

    @property
    def max_connections(self) -> int:
        return self._max_connections

    @property
    def max_symbols_per_client(self) -> int:
        return self._max_symbols_per_client

    def can_accept(self) -> bool:
        return len(self._clients) < self._max_connections

    def symbols_for(self, ws: Any) -> frozenset[str]:
        return frozenset(self._client_symbols.get(ws, ()))

    def add(self, ws: Any, symbols: Iterable[str] = ()) -> bool:
        """Register a WebSocket (up to ``max_connections``) and optionally subscribe."""
        if ws not in self._clients:
            if len(self._clients) >= self._max_connections:
                return False
            self._clients.add(ws)
            self._client_symbols[ws] = set()
        if symbols:
            self.subscribe(ws, symbols)
        return True

    def remove(self, ws: Any) -> None:
        """Unregister a WebSocket and clean up all empty symbol buckets."""
        self._clients.discard(ws)
        subscribed = self._client_symbols.pop(ws, set())
        for sym in subscribed:
            bucket = self._subscribers.get(sym)
            if bucket is not None:
                bucket.discard(ws)
                if not bucket:
                    del self._subscribers[sym]

    def subscribe(self, ws: Any, symbols: Iterable[str]) -> tuple[list[str], list[str]]:
        """
        Subscribe *ws* to *symbols* respecting ``max_symbols_per_client``.
        Returns ``(added_symbols, rejected_over_limit)``.
        """
        if ws not in self._clients and not self.add(ws):
            return [], [_norm_symbol(s) for s in symbols]

        current = self._client_symbols[ws]
        added: list[str] = []
        rejected: list[str] = []
        for raw_sym in symbols:
            sym = _norm_symbol(raw_sym)
            if not sym or sym in current:
                continue
            if len(current) >= self._max_symbols_per_client:
                rejected.append(sym)
                continue
            current.add(sym)
            self._subscribers.setdefault(sym, set()).add(ws)
            added.append(sym)
        return added, rejected

    def unsubscribe(self, ws: Any, symbols: Iterable[str]) -> list[str]:
        """Remove *symbols* from *ws*'s subscriptions. Returns removed symbols."""
        current = self._client_symbols.get(ws)
        if not current:
            return []
        removed: list[str] = []
        for raw_sym in symbols:
            sym = _norm_symbol(raw_sym)
            if sym not in current:
                continue
            current.discard(sym)
            bucket = self._subscribers.get(sym)
            if bucket is not None:
                bucket.discard(ws)
                if not bucket:
                    del self._subscribers[sym]
            removed.append(sym)
        return removed

    async def broadcast(self, symbol: str, message: str | dict[str, Any]) -> int:
        """
        Fan out *message* to all WebSockets watching *symbol*.
        A failing send removes only that socket and never interrupts other sends.
        """
        sym = _norm_symbol(symbol)
        targets = list(self._subscribers.get(sym, ()))
        if not targets:
            return 0
        payload = json.dumps(message) if isinstance(message, dict) else str(message)
        results = await asyncio.gather(
            *(ws.send_text(payload) for ws in targets),
            return_exceptions=True,
        )
        sent = 0
        for ws, res in zip(targets, results):
            if isinstance(res, BaseException):
                logger.debug("Removing WS client after send failure on %s: %s", sym, res)
                self.remove(ws)
            else:
                sent += 1
        return sent

    async def handle_pubsub_message(self, msg: Any) -> int:
        """Dispatch a Redis pub/sub message dict to matching subscribers."""
        if not isinstance(msg, dict):
            return 0
        msg_type = _decode_str(msg.get("type", ""))
        if msg_type not in ("message", "pmessage"):
            return 0
        channel = _decode_str(msg.get("channel", ""))
        if not channel.startswith(CHANNEL_PREFIX):
            return 0
        symbol = channel[len(CHANNEL_PREFIX):]
        data = _decode_str(msg.get("data", ""))
        return await self.broadcast(symbol, data)

    async def _run_listener(self) -> None:
        assert self._stop_event is not None
        backoff = _BACKOFF_INITIAL_S
        while not self._stop_event.is_set():
            client = None
            pubsub = None
            try:
                client = self._async_redis_factory()
                pubsub = client.pubsub()
                await pubsub.psubscribe(CHANNEL_PATTERN)
                logger.info("PriceHub subscribed to Redis pattern %s", CHANNEL_PATTERN)
                backoff = _BACKOFF_INITIAL_S
                while not self._stop_event.is_set():
                    msg = await pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=1.0,
                    )
                    if msg is not None:
                        await self.handle_pubsub_message(msg)
                    else:
                        # Yield control cleanly even if a fake pubsub returns immediately.
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning(
                    "PriceHub Redis listener error (reconnecting in %.1fs): %s",
                    backoff,
                    exc,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, _BACKOFF_MAX_S)
            finally:
                if pubsub is not None:
                    with contextlib.suppress(Exception):
                        await pubsub.aclose()
                if client is not None:
                    with contextlib.suppress(Exception):
                        await client.aclose()

    async def start(self) -> None:
        """Start the shared async Redis pub/sub listener task."""
        if self._listener_task is not None and not self._listener_task.done():
            return
        self._stop_event = asyncio.Event()
        self._listener_task = asyncio.create_task(self._run_listener())

    async def stop(self) -> None:
        """Stop the listener task gracefully."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._listener_task is not None:
            self._listener_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._listener_task
            self._listener_task = None
