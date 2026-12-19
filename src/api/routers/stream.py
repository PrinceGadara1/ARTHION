"""
src/api/routers/stream.py

Async WebSocket endpoint (``/ws/prices``) with Origin check, pre-accept JWT
or single-use ticket auth, symbol validation, cached initial snapshots, and
ping/pong heartbeat.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
import json
from typing import Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from config import settings
from src.api.deps import get_store
from src.api.schemas import VALID_SYMBOLS, normalize_symbol
from src.auth.tokens import TokenError, decode_token
from src.database import redis_cache
from src.database.data_store import DataStore
from src.streaming.hub import PriceHub
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["stream"])

_CLOSE_POLICY_VIOLATION = 1008
_CLOSE_TRY_AGAIN_LATER = 1013
_CLOSE_GOING_AWAY = 1001
_WS_TICKET_PREFIX = "wsticket:"
WS_VALID_SYMBOLS: frozenset[str] = VALID_SYMBOLS | frozenset(
    k.strip().upper() for k in settings.INDEX_TICKERS
)


def _is_allowed_origin(origin: str | None) -> bool:
    """Allow missing Origin (non-browser clients) or origins listed in WS_ALLOWED_ORIGINS."""
    if origin is None or not origin.strip():
        return True
    cleaned = origin.strip().rstrip("/")
    allowed = {o.strip().rstrip("/") for o in settings.WS_ALLOWED_ORIGINS if o.strip()}
    return cleaned in allowed


def _validate_ws_ticket(
    ticket: str | None,
    *,
    store: DataStore,
    redis_client: Any,
) -> dict[str, Any] | None:
    """Atomically consume a single-use Redis WS ticket via GETDEL and load active user."""
    if not ticket:
        return None
    stored_uid = redis_client.getdel(f"{_WS_TICKET_PREFIX}{ticket}")
    if isinstance(stored_uid, bytes):
        stored_uid = stored_uid.decode("utf-8")
    if stored_uid is None:
        return None
    try:
        user_id = int(stored_uid)
    except (TypeError, ValueError):
        return None

    user = store.get_user_by_id(user_id)
    if user is None or not user.get("is_active", False):
        return None
    return user


def _validate_ws_token(
    token: str | None,
    *,
    store: DataStore,
    redis_client: Any,
    clock: Callable[[], float] | None,
) -> dict[str, Any] | None:
    if not token:
        return None
    try:
        claims = decode_token(
            token,
            "access",
            redis_client=redis_client,
            clock=clock,
        )
        user_id = int(claims["sub"])
    except (TokenError, TypeError, ValueError):
        return None

    user = store.get_user_by_id(user_id)
    if user is None or not user.get("is_active", False):
        return None
    return user


def _split_valid_symbols(raw_symbols: list[Any]) -> tuple[list[str], list[str]]:
    valid: list[str] = []
    invalid: list[str] = []
    for item in raw_symbols:
        if not isinstance(item, str):
            invalid.append(str(item))
            continue
        cleaned = normalize_symbol(item)
        if cleaned and cleaned in WS_VALID_SYMBOLS:
            if cleaned not in valid:
                valid.append(cleaned)
        else:
            invalid.append(cleaned or item)
    return valid, invalid


def _read_cached_prices(redis_client: Any, symbols: list[str]) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    if not symbols:
        return snapshots
    for sym in symbols:
        try:
            raw = redis_client.get(f"price:{sym}")
            if raw is None:
                continue
            price = float(raw)
        except Exception:
            continue
        snapshots.append({"symbol": sym, "price": price, "ts": None, "cached": True})
    return snapshots


async def _send_cached_snapshots(
    websocket: WebSocket,
    redis_client: Any,
    symbols: list[str],
) -> None:
    if not symbols:
        return
    snapshots = await run_in_threadpool(_read_cached_prices, redis_client, symbols)
    for snap in snapshots:
        await websocket.send_text(json.dumps(snap))


async def _heartbeat_loop(
    websocket: WebSocket,
    get_last_activity: Callable[[], float],
) -> None:
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(settings.WS_PING_INTERVAL_SECONDS)
        if loop.time() - get_last_activity() >= settings.WS_PONG_TIMEOUT_SECONDS:
            logger.info("Closing idle WebSocket client (pong timeout)")
            with contextlib.suppress(Exception):
                await websocket.close(code=_CLOSE_GOING_AWAY)
            return
        try:
            await websocket.send_text(json.dumps({"type": "ping"}))
        except Exception:
            return


@router.websocket("/ws/prices")
async def ws_prices(
    websocket: WebSocket,
    store: DataStore = Depends(get_store),
) -> None:
    """
    Stream live NIFTY 50 stock and benchmark index price ticks over WebSocket.
    Requires ``?ticket=<single-use ticket>`` or ``?token=<access JWT>`` validated
    before ``accept()`` (invalid/expired/reused or disallowed Origin -> 1008).
    """
    origin = websocket.headers.get("origin")
    if not _is_allowed_origin(origin):
        logger.warning("Rejected WebSocket connection from disallowed Origin: %s", origin)
        await websocket.close(code=_CLOSE_POLICY_VIOLATION)
        return

    app_state = websocket.app.state
    redis_factory: Callable[[], Any] | None = getattr(app_state, "redis_client_factory", None)
    clock: Callable[[], float] | None = getattr(app_state, "rate_limit_clock", None)
    hub: PriceHub = app_state.hub
    redis_client = (redis_factory or redis_cache.get_client)()

    ticket = websocket.query_params.get("ticket")
    token = websocket.query_params.get("token")
    try:
        if ticket is not None:
            user = await run_in_threadpool(
                _validate_ws_ticket,
                ticket,
                store=store,
                redis_client=redis_client,
            )
        else:
            user = await run_in_threadpool(
                _validate_ws_token,
                token,
                store=store,
                redis_client=redis_client,
                clock=clock,
            )
    except Exception as exc:
        logger.warning("WebSocket auth check failed closed: %s", exc)
        await websocket.close(code=_CLOSE_POLICY_VIOLATION)
        return

    if user is None:
        await websocket.close(code=_CLOSE_POLICY_VIOLATION)
        return

    if not hub.can_accept():
        logger.warning("WebSocket connection cap (%d) reached", hub.max_connections)
        await websocket.close(code=_CLOSE_TRY_AGAIN_LATER)
        return

    await websocket.accept()
    if not hub.add(websocket):
        await websocket.close(code=_CLOSE_TRY_AGAIN_LATER)
        return

    loop = asyncio.get_running_loop()
    last_activity = loop.time()
    heartbeat_task = asyncio.create_task(
        _heartbeat_loop(websocket, lambda: last_activity)
    )

    try:
        # Optional initial subscriptions passed as ?symbols=RELIANCE,TCS
        initial_param = websocket.query_params.get("symbols", "").strip()
        if initial_param:
            raw_initial = [s for s in initial_param.split(",") if s.strip()]
            valid, invalid = _split_valid_symbols(raw_initial)
            if invalid:
                await websocket.send_text(
                    json.dumps({"error": f"Invalid symbol(s): {', '.join(invalid)}"})
                )
            if valid:
                added, rejected = hub.subscribe(websocket, valid)
                if rejected:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "error": (
                                    f"Max symbols per client ({hub.max_symbols_per_client}) "
                                    f"exceeded for: {', '.join(rejected)}"
                                )
                            }
                        )
                    )
                await _send_cached_snapshots(websocket, redis_client, added)

        while True:
            raw_text = await websocket.receive_text()
            last_activity = loop.time()

            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"error": "Invalid JSON message"}))
                continue

            if not isinstance(msg, dict):
                await websocket.send_text(json.dumps({"error": "Message must be a JSON object"}))
                continue

            msg_type = str(msg.get("type", "")).strip().lower()
            action = str(msg.get("action", "")).strip().lower()

            if msg_type == "pong" or action == "pong":
                continue
            if msg_type == "ping" or action == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
                continue

            if action not in ("subscribe", "unsubscribe"):
                await websocket.send_text(
                    json.dumps({"error": "Invalid action; expected 'subscribe' or 'unsubscribe'"})
                )
                continue

            symbols_raw = msg.get("symbols")
            if not isinstance(symbols_raw, list):
                await websocket.send_text(json.dumps({"error": "'symbols' must be a list"}))
                continue

            valid, invalid = _split_valid_symbols(symbols_raw)
            if invalid:
                await websocket.send_text(
                    json.dumps({"error": f"Invalid symbol(s): {', '.join(invalid)}"})
                )

            if action == "subscribe" and valid:
                added, rejected = hub.subscribe(websocket, valid)
                if rejected:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "error": (
                                    f"Max symbols per client ({hub.max_symbols_per_client}) "
                                    f"exceeded for: {', '.join(rejected)}"
                                )
                            }
                        )
                    )
                await websocket.send_text(
                    json.dumps(
                        {"type": "subscribed", "symbols": sorted(hub.symbols_for(websocket))}
                    )
                )
                await _send_cached_snapshots(websocket, redis_client, added)
            elif action == "unsubscribe" and valid:
                hub.unsubscribe(websocket, valid)
                await websocket.send_text(
                    json.dumps(
                        {"type": "unsubscribed", "symbols": sorted(hub.symbols_for(websocket))}
                    )
                )
    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected (user_id=%s)", user["id"])
    except Exception as exc:
        logger.debug("WebSocket loop ended (user_id=%s): %s", user["id"], exc)
    finally:
        heartbeat_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task
        hub.remove(websocket)
