"""
tests/test_api_ws.py

Offline tests for the /ws/prices WebSocket endpoint and PriceHub fan-out
(Step 3.2-S5): auth before accept, subscription routing, cached snapshot,
invalid symbol error without disconnect, multi-client fan-out, and heartbeat.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
import json
import time
from typing import Any

import fakeredis
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app
from src.auth.tokens import create_access_token
from src.streaming.hub import PriceHub

_TEST_SECRET = "w" * 48


class _FakeUserStore:
    def __init__(self) -> None:
        self._users = {
            1: {"id": 1, "email": "alice@example.com", "tier": "free", "is_active": True},
            2: {"id": 2, "email": "bob@example.com", "tier": "premium", "is_active": True},
        }

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def close(self) -> None:
        pass


class _FakeAsyncPubSub:
    def __init__(self, broker: _FakePubSubBroker) -> None:
        self._broker = broker
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def psubscribe(self, pattern: str) -> None:
        self._broker.register(pattern, self._queue)

    async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 1.0):
        del ignore_subscribe_messages
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def aclose(self) -> None:
        self._broker.unregister(self._queue)


class _FakePubSubBroker:
    def __init__(self) -> None:
        self._listeners: list[tuple[str, asyncio.Queue[dict[str, Any]]]] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    def register(self, pattern: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._loop = asyncio.get_running_loop()
        self._listeners.append((pattern, queue))

    def unregister(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._listeners = [(p, q) for p, q in self._listeners if q is not queue]

    def publish(self, symbol: str, payload: dict[str, Any]) -> None:
        msg = {
            "type": "pmessage",
            "pattern": "prices:*",
            "channel": f"prices:{symbol}",
            "data": json.dumps(payload),
        }
        assert self._loop is not None
        for _pattern, queue in list(self._listeners):
            self._loop.call_soon_threadsafe(queue.put_nowait, msg)

    def make_client(self) -> _FakeAsyncRedis:
        return _FakeAsyncRedis(self)


class _FakeAsyncRedis:
    def __init__(self, broker: _FakePubSubBroker) -> None:
        self._broker = broker

    def pubsub(self) -> _FakeAsyncPubSub:
        return _FakeAsyncPubSub(self._broker)

    async def aclose(self) -> None:
        pass


@pytest.fixture
def ws_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "WS_PING_INTERVAL_SECONDS", 30)
    monkeypatch.setattr(settings, "WS_PONG_TIMEOUT_SECONDS", 60)

    store = _FakeUserStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    broker = _FakePubSubBroker()
    hub = PriceHub(async_redis_factory=broker.make_client)

    app = create_app(
        redis_client_factory=lambda: fake_redis,
        hub=hub,
    )

    def _override_store() -> Generator[_FakeUserStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override_store
    tok1, _, _ = create_access_token(1, "free")
    tok2, _, _ = create_access_token(2, "premium")

    with TestClient(app) as client:
        yield client, hub, broker, fake_redis, tok1, tok2


def _wait_for_listener(broker: _FakePubSubBroker) -> None:
    import time

    for _ in range(50):
        if broker._loop is not None and broker._listeners:
            return
        time.sleep(0.01)
    raise AssertionError("PriceHub listener did not subscribe in time")


def test_ws_rejects_missing_and_invalid_token(ws_env) -> None:
    client, hub, _broker, _redis, _tok1, _tok2 = ws_env

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/prices"):
            pass
    assert exc_info.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_info2:
        with client.websocket_connect("/ws/prices?token=not-a-valid-jwt"):
            pass
    assert exc_info2.value.code == 1008
    assert hub.connection_count == 0


def test_ws_subscribe_cached_snapshot_and_symbol_filtering(ws_env) -> None:
    client, hub, broker, fake_redis, tok1, _tok2 = ws_env
    _wait_for_listener(broker)
    fake_redis.set("price:TCS", "4010.5", ex=60)

    with client.websocket_connect(f"/ws/prices?token={tok1}") as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["TCS"]}))
        ack = json.loads(ws.receive_text())
        assert ack == {"type": "subscribed", "symbols": ["TCS"]}

        snap = json.loads(ws.receive_text())
        assert snap["symbol"] == "TCS"
        assert snap["price"] == 4010.5
        assert snap["cached"] is True

        # Publish INFY first (should NOT be delivered), then TCS (MUST be delivered)
        broker.publish("INFY", {"symbol": "INFY", "price": 1900.0, "ts": "2026-12-19T06:00:00Z"})
        broker.publish("TCS", {"symbol": "TCS", "price": 4012.0, "ts": "2026-12-19T06:00:05Z"})

        tick = json.loads(ws.receive_text())
        assert tick == {"symbol": "TCS", "price": 4012.0, "ts": "2026-12-19T06:00:05Z"}

    assert hub.connection_count == 0


def test_ws_invalid_symbol_sends_error_and_stays_open(ws_env) -> None:
    client, hub, broker, _redis, tok1, _tok2 = ws_env
    _wait_for_listener(broker)

    with client.websocket_connect(f"/ws/prices?token={tok1}") as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["XYZZ", "RELIANCE"]}))
        err = json.loads(ws.receive_text())
        assert "error" in err and "XYZZ" in err["error"]

        ack = json.loads(ws.receive_text())
        assert ack == {"type": "subscribed", "symbols": ["RELIANCE"]}

        broker.publish("RELIANCE", {"symbol": "RELIANCE", "price": 1260.0, "ts": "2026-12-19T06:01:00Z"})
        tick = json.loads(ws.receive_text())
        assert tick["symbol"] == "RELIANCE"
        assert tick["price"] == 1260.0

    assert hub.connection_count == 0


def test_ws_two_clients_fanout_and_independent_disconnect(ws_env) -> None:
    client, hub, broker, _redis, tok1, tok2 = ws_env
    _wait_for_listener(broker)

    with client.websocket_connect(f"/ws/prices?token={tok1}") as ws1:
        ws1.send_text(json.dumps({"action": "subscribe", "symbols": ["RELIANCE"]}))
        assert json.loads(ws1.receive_text())["type"] == "subscribed"

        with client.websocket_connect(f"/ws/prices?token={tok2}") as ws2:
            ws2.send_text(json.dumps({"action": "subscribe", "symbols": ["RELIANCE"]}))
            assert json.loads(ws2.receive_text())["type"] == "subscribed"
            assert hub.connection_count == 2

            broker.publish("RELIANCE", {"symbol": "RELIANCE", "price": 1265.0, "ts": "2026-12-19T06:02:00Z"})
            assert json.loads(ws1.receive_text())["price"] == 1265.0
            assert json.loads(ws2.receive_text())["price"] == 1265.0

        # ws2 disconnected; ws1 stays alive and continues receiving ticks
        assert hub.connection_count == 1
        broker.publish("RELIANCE", {"symbol": "RELIANCE", "price": 1266.0, "ts": "2026-12-19T06:02:15Z"})
        assert json.loads(ws1.receive_text())["price"] == 1266.0

    assert hub.connection_count == 0


def test_ws_heartbeat_ping_and_idle_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "WS_PING_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(settings, "WS_PONG_TIMEOUT_SECONDS", 0.12)

    store = _FakeUserStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    broker = _FakePubSubBroker()
    hub = PriceHub(async_redis_factory=broker.make_client)
    app = create_app(redis_client_factory=lambda: fake_redis, hub=hub)
    app.dependency_overrides[get_store] = lambda: store
    tok1, _, _ = create_access_token(1, "free")

    with TestClient(app) as client:
        with client.websocket_connect(f"/ws/prices?token={tok1}") as ws:
            ping = json.loads(ws.receive_text())
            assert ping == {"type": "ping"}
            # Do not send pong -> server drops client after timeout
            with pytest.raises(WebSocketDisconnect) as exc_info:
                for _ in range(10):
                    ws.receive_text()
            assert exc_info.value.code == 1001
        assert hub.connection_count == 0


def _issue_ticket(client: TestClient, access_token: str) -> str:
    resp = client.post(
        f"{API_PREFIX}/auth/ws-ticket",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert resp.status_code == 200
    return resp.json()["ticket"]


def test_ws_ticket_single_use_and_unknown_rejected(ws_env) -> None:
    client, hub, broker, _redis, tok1, _tok2 = ws_env
    _wait_for_listener(broker)

    ticket = _issue_ticket(client, tok1)
    with client.websocket_connect(f"/ws/prices?ticket={ticket}") as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["TCS"]}))
        assert json.loads(ws.receive_text()) == {"type": "subscribed", "symbols": ["TCS"]}
        broker.publish("TCS", {"symbol": "TCS", "price": 4015.0, "ts": "2026-12-19T06:03:00Z"})
        assert json.loads(ws.receive_text())["price"] == 4015.0

    # Reusing the same single-use ticket must be rejected before accept (1008).
    with pytest.raises(WebSocketDisconnect) as exc_reuse:
        with client.websocket_connect(f"/ws/prices?ticket={ticket}"):
            pass
    assert exc_reuse.value.code == 1008

    # Unknown or empty ticket must be rejected before accept (1008).
    for bad in ("does-not-exist", ""):
        with pytest.raises(WebSocketDisconnect) as exc_bad:
            with client.websocket_connect(f"/ws/prices?ticket={bad}"):
                pass
        assert exc_bad.value.code == 1008
    assert hub.connection_count == 0


def test_ws_ticket_expired_rejected(ws_env, monkeypatch: pytest.MonkeyPatch) -> None:
    client, hub, _broker, _redis, tok1, _tok2 = ws_env

    base_now = time.time()
    monkeypatch.setattr(time, "time", lambda: base_now)
    ticket = _issue_ticket(client, tok1)

    # Advance past WS_TICKET_TTL_SECONDS so fakeredis expires the key.
    monkeypatch.setattr(time, "time", lambda: base_now + settings.WS_TICKET_TTL_SECONDS + 1)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/ws/prices?ticket={ticket}"):
            pass
    assert exc_info.value.code == 1008
    assert hub.connection_count == 0


def test_ws_ticket_deactivated_user_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    store = _FakeUserStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    broker = _FakePubSubBroker()
    hub = PriceHub(async_redis_factory=broker.make_client)
    app = create_app(redis_client_factory=lambda: fake_redis, hub=hub)
    app.dependency_overrides[get_store] = lambda: store
    tok1, _, _ = create_access_token(1, "free")

    with TestClient(app) as client:
        ticket = _issue_ticket(client, tok1)
        store._users[1]["is_active"] = False
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(f"/ws/prices?ticket={ticket}"):
                pass
        assert exc_info.value.code == 1008
        assert fake_redis.get(f"wsticket:{ticket}") is None
        assert hub.connection_count == 0


def test_ws_origin_check(ws_env, monkeypatch: pytest.MonkeyPatch) -> None:
    client, hub, _broker, _redis, tok1, _tok2 = ws_env
    monkeypatch.setattr(settings, "WS_ALLOWED_ORIGINS", ["http://localhost:3000"])

    # Disallowed Origin rejected before accept (1008) without consuming ticket.
    ticket = _issue_ticket(client, tok1)
    with pytest.raises(WebSocketDisconnect) as exc_bad:
        with client.websocket_connect(
            f"/ws/prices?ticket={ticket}",
            headers={"Origin": "https://evil.example.com"},
        ):
            pass
    assert exc_bad.value.code == 1008
    assert hub.connection_count == 0

    # Allowed Origin succeeds using the unconsumed ticket.
    with client.websocket_connect(
        f"/ws/prices?ticket={ticket}",
        headers={"Origin": "http://localhost:3000"},
    ) as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["INFY"]}))
        assert json.loads(ws.receive_text()) == {"type": "subscribed", "symbols": ["INFY"]}

    # Missing Origin (non-browser clients like Locust) succeeds.
    with client.websocket_connect(f"/ws/prices?token={tok1}") as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["INFY"]}))
        assert json.loads(ws.receive_text()) == {"type": "subscribed", "symbols": ["INFY"]}
    assert hub.connection_count == 0


def test_ws_index_tick_and_mixed_subscribe_with_stocks(ws_env) -> None:
    client, hub, broker, fake_redis, tok1, _tok2 = ws_env
    _wait_for_listener(broker)
    fake_redis.set("price:NIFTY50", "24500.5", ex=60)

    # Single subscribe message mixing index (NIFTY50) and stock (TCS) succeeds.
    with client.websocket_connect(f"/ws/prices?token={tok1}") as ws:
        ws.send_text(json.dumps({"action": "subscribe", "symbols": ["NIFTY50", "TCS"]}))
        ack = json.loads(ws.receive_text())
        assert ack == {"type": "subscribed", "symbols": ["NIFTY50", "TCS"]}

        snap = json.loads(ws.receive_text())
        assert snap == {"symbol": "NIFTY50", "price": 24500.5, "ts": None, "cached": True}

        broker.publish("NIFTY50", {"symbol": "NIFTY50", "price": 24512.0, "ts": "2026-12-19T06:05:00Z"})
        broker.publish("TCS", {"symbol": "TCS", "price": 4015.0, "ts": "2026-12-19T06:05:01Z"})

        msg1 = json.loads(ws.receive_text())
        msg2 = json.loads(ws.receive_text())
        assert {msg1["symbol"], msg2["symbol"]} == {"NIFTY50", "TCS"}
        by_sym = {msg1["symbol"]: msg1, msg2["symbol"]: msg2}
        assert by_sym["NIFTY50"]["price"] == 24512.0
        assert by_sym["TCS"]["price"] == 4015.0

    # REST validation must NOT accept index symbols.
    for idx_sym in ("NIFTY50", "SENSEX"):
        resp = client.get(f"{API_PREFIX}/stocks/{idx_sym}")
        assert resp.status_code == 404
    assert hub.connection_count == 0
