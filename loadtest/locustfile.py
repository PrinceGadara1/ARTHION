"""
loadtest/locustfile.py

Locust load test for ARTHION WebSocket streaming (/ws/prices) and REST API
(Step 3.2 - S7). Each virtual user registers/logs in once from a bounded pool,
opens a WebSocket connection, subscribes to 3 random NIFTY 50 symbols, answers
server pings, records tick latency (receive time minus tick ``ts``), and sends
low-weight ``GET /api/v1/stocks`` requests.
"""

from __future__ import annotations

from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import random
import struct
import sys
import time
from urllib.parse import quote, urlsplit, urlunsplit

import gevent
from gevent.lock import Semaphore
from locust import HttpUser, between, events, task
import websocket

# Ensure repo root is importable when invoked via `locust -f loadtest/locustfile.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import API_PREFIX, NIFTY_50_TICKERS
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SYMBOLS: list[str] = [s.strip().upper().removesuffix(".NS") for s in NIFTY_50_TICKERS]
_SUBSCRIBE_COUNT = 3
_USER_POOL_SIZE = max(1, int(os.getenv("LOADTEST_USER_POOL_SIZE", "200")))
_TEST_PASSWORD = os.getenv("LOADTEST_PASSWORD", "LoadTestPass123!")
_RECONNECT_WAIT_S = float(os.getenv("LOADTEST_RECONNECT_WAIT_S", "5.0"))

_user_counter = itertools.count()
_token_cache_lock = Semaphore()
_token_cache: dict[str, str] = {}
_registered_emails: set[str] = set()


def _build_ws_url(http_host: str, token: str) -> str:
    """Convert an HTTP(S) base host URL to a WS(S) ``/ws/prices`` URL."""
    parts = urlsplit(http_host.rstrip("/"))
    scheme = "wss" if parts.scheme == "https" else "ws"
    path = f"{parts.path}/ws/prices" if parts.path else "/ws/prices"
    query = f"token={quote(token, safe='')}"
    return urlunsplit((scheme, parts.netloc, path, query, ""))


def _extract_close_code(payload: bytes | str | None) -> int | None:
    """Extract the 2-byte RFC 6455 close code from a close frame payload."""
    if not payload or len(payload) < 2:
        return None
    raw = payload.encode("utf-8", errors="ignore") if isinstance(payload, str) else payload
    if len(raw) < 2:
        return None
    return struct.unpack("!H", raw[:2])[0]


def _parse_tick_latency_ms(ts_raw: str) -> float | None:
    """Compute non-negative latency in ms between ISO tick timestamp and UTC now."""
    try:
        tick_dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        if tick_dt.tzinfo is None:
            tick_dt = tick_dt.replace(tzinfo=timezone.utc)
        now_dt = datetime.now(timezone.utc)
        return max(0.0, (now_dt - tick_dt).total_seconds() * 1000.0)
    except (TypeError, ValueError):
        return None


def _fire_ws_event(
    name: str,
    response_time_ms: float = 0.0,
    response_length: int = 0,
    exception: Exception | None = None,
) -> None:
    events.request.fire(
        request_type="WS",
        name=name,
        response_time=response_time_ms,
        response_length=response_length,
        exception=exception,
    )


class ArthionStreamUser(HttpUser):
    """Virtual user holding a live ``/ws/prices`` stream plus light REST traffic."""

    wait_time = between(10, 20)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        slot = next(_user_counter) % _USER_POOL_SIZE
        self._email = f"loadtest_{slot}@example.com"
        self._token: str | None = None
        self._symbols: list[str] = random.sample(
            _SYMBOLS, k=min(_SUBSCRIBE_COUNT, len(_SYMBOLS))
        )
        self._ws: websocket.WebSocket | None = None
        self._listener: gevent.Greenlet | None = None
        self._running = False
        self._next_reconnect_at = 0.0

    def _authenticate(self, *, force_login: bool = False) -> str | None:
        """Register (once) and log in via the pooled credentials, caching the JWT."""
        if not force_login:
            with _token_cache_lock:
                cached = _token_cache.get(self._email)
            if cached:
                return cached

        with _token_cache_lock:
            if not force_login and self._email in _token_cache:
                return _token_cache[self._email]

            if self._email not in _registered_emails:
                with self.client.post(
                    f"{API_PREFIX}/auth/register",
                    json={"email": self._email, "password": _TEST_PASSWORD},
                    name=f"POST {API_PREFIX}/auth/register",
                    catch_response=True,
                ) as reg_resp:
                    if reg_resp.status_code in (201, 409):
                        reg_resp.success()
                        _registered_emails.add(self._email)
                    else:
                        reg_resp.failure(f"register returned {reg_resp.status_code}")

            with self.client.post(
                f"{API_PREFIX}/auth/login",
                json={"email": self._email, "password": _TEST_PASSWORD},
                name=f"POST {API_PREFIX}/auth/login",
                catch_response=True,
            ) as login_resp:
                if login_resp.status_code != 200:
                    login_resp.failure(f"login returned {login_resp.status_code}")
                    return None
                token = login_resp.json().get("access_token")
                if not token:
                    login_resp.failure("missing access_token in login response")
                    return None
                login_resp.success()
                _token_cache[self._email] = token
                return token

    def _close_ws(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _connect_and_subscribe(self) -> bool:
        if not self._token:
            self._token = self._authenticate()
            if not self._token:
                return False

        ws_url = _build_ws_url(self.host or "http://localhost:8000", self._token)
        t0 = time.perf_counter()
        try:
            ws = websocket.create_connection(ws_url, timeout=10)
            ws.settimeout(2.0)
        except websocket.WebSocketBadStatusException as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status = getattr(exc, "status_code", "unknown")
            _fire_ws_event(
                f"ws:rejected_http_{status}",
                response_time_ms=elapsed_ms,
                exception=exc,
            )
            logger.debug("WS handshake rejected for %s: HTTP %s", self._email, status)
            return False
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _fire_ws_event("ws:connect", response_time_ms=elapsed_ms, exception=exc)
            logger.debug("WS connect failed for %s: %s", self._email, exc)
            return False

        self._ws = ws
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _fire_ws_event("ws:connect", response_time_ms=elapsed_ms)

        try:
            ws.send(json.dumps({"action": "subscribe", "symbols": self._symbols}))
        except Exception as exc:
            _fire_ws_event("ws:subscribe", exception=exc)
            self._close_ws()
            return False
        return True

    def _handle_text_message(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            _fire_ws_event("ws:bad_json", exception=ValueError("invalid JSON frame"))
            return

        if not isinstance(msg, dict):
            return

        msg_type = msg.get("type")
        if msg_type == "ping":
            ws = self._ws
            if ws is not None:
                try:
                    ws.send(json.dumps({"type": "pong"}))
                except Exception:
                    pass
            return

        if msg_type in ("pong", "subscribed", "unsubscribed"):
            return

        if "error" in msg:
            _fire_ws_event("ws:server_error", exception=RuntimeError(str(msg["error"])))
            return

        # Skip initial cached snapshots (ts is null and cached is true).
        if msg.get("cached") is True or not msg.get("ts"):
            return

        if "symbol" in msg and "price" in msg:
            latency_ms = _parse_tick_latency_ms(str(msg["ts"]))
            if latency_ms is not None:
                _fire_ws_event(
                    "ws:tick_latency",
                    response_time_ms=latency_ms,
                    response_length=len(raw_text),
                )

    def _listen_loop(self) -> None:
        while self._running:
            if self._ws is None:
                if time.monotonic() < self._next_reconnect_at:
                    gevent.sleep(0.5)
                    continue
                if not self._connect_and_subscribe():
                    self._next_reconnect_at = time.monotonic() + _RECONNECT_WAIT_S
                    gevent.sleep(0.5)
                    continue

            ws = self._ws
            try:
                frame = ws.recv_frame()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as exc:
                if not self._running:
                    break
                _fire_ws_event("ws:disconnect", exception=exc)
                logger.debug("WS receive error for %s: %s", self._email, exc)
                self._close_ws()
                self._next_reconnect_at = time.monotonic() + _RECONNECT_WAIT_S
                continue

            if frame is None:
                continue

            if frame.opcode == websocket.ABNF.OPCODE_PING:
                # Reply to server protocol-level keepalive pings (uvicorn closes with 1011 otherwise).
                try:
                    ws.pong(frame.data or b"")
                except Exception:
                    pass
                continue

            if frame.opcode == websocket.ABNF.OPCODE_CLOSE:
                if not self._running:
                    break
                close_code = _extract_close_code(frame.data)
                if close_code == 1013:
                    name = "ws:rejected_1013"
                elif close_code == 1008:
                    name = "ws:auth_closed_1008"
                    self._token = None
                else:
                    name = f"ws:closed_{close_code or 'unknown'}"
                _fire_ws_event(name, exception=RuntimeError(f"closed with code {close_code}"))
                self._close_ws()
                self._next_reconnect_at = time.monotonic() + _RECONNECT_WAIT_S
                continue

            if frame.opcode == websocket.ABNF.OPCODE_TEXT:
                raw_text = (
                    frame.data.decode("utf-8", errors="replace")
                    if isinstance(frame.data, (bytes, bytearray))
                    else str(frame.data)
                )
                self._handle_text_message(raw_text)

    def on_start(self) -> None:
        self._running = True
        self._token = self._authenticate()
        self._listener = gevent.spawn(self._listen_loop)

    def on_stop(self) -> None:
        self._running = False
        self._close_ws()
        if self._listener is not None:
            self._listener.kill(block=False)
            self._listener = None

    @task(1)
    def get_stocks(self) -> None:
        """Low-weight REST call alongside the open WebSocket stream."""
        self.client.get(f"{API_PREFIX}/stocks", name=f"GET {API_PREFIX}/stocks")
