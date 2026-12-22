"""
tests/test_alerts_worker.py

Offline unit tests for price alert evaluation, Web Push sender classification,
atomic claiming race, 410 cleanup, retry path, and market-hours guard (B9).
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import threading
import types
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis
import pytest

from src.alerts import sender as sender_mod
from src.alerts.evaluator import build_payload, is_triggered
from src.alerts.worker import MAX_ALERT_ATTEMPTS, run_once

IST = ZoneInfo("Asia/Kolkata")
OPEN_TIME = datetime(2026, 12, 21, 10, 30, tzinfo=IST)   # Monday 10:30 IST
CLOSED_TIME = datetime(2026, 12, 19, 10, 30, tzinfo=IST)  # Saturday 10:30 IST


class _FakeAlertStore:
    def __init__(
        self,
        alerts: list[dict[str, Any]] | None = None,
        subs: dict[int, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.alerts: dict[int, dict[str, Any]] = {
            int(a["id"]): {"attempts": 0, "status": "active", **a}
            for a in (alerts or [])
        }
        self.subs: dict[int, list[dict[str, Any]]] = {
            int(uid): [dict(s) for s in rows]
            for uid, rows in (subs or {}).items()
        }
        self.list_active_calls = 0
        self.marked_success: list[int] = []
        self.deleted_subs: list[tuple[int, str]] = []

    def list_active_alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            self.list_active_calls += 1
            return [dict(a) for a in self.alerts.values() if a["status"] == "active"]

    def claim_alert(
        self,
        alert_id: int,
        triggered_price: float,
        triggered_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self.alerts.get(int(alert_id))
            if row is None or row["status"] != "active":
                return None
            row["status"] = "triggered"
            row["triggered_price"] = float(triggered_price)
            row["triggered_at"] = triggered_at
            row["attempts"] = int(row.get("attempts", 0)) + 1
            return dict(row)

    def requeue_alert(self, alert_id: int, *, max_attempts: int = 3) -> bool:
        with self._lock:
            row = self.alerts.get(int(alert_id))
            if row is None or row["status"] != "triggered":
                return False
            if int(row.get("attempts", 0)) >= max_attempts:
                return False
            row["status"] = "active"
            row["triggered_at"] = None
            row["triggered_price"] = None
            return True

    def list_push_subscriptions(self, user_id: int) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self.subs.get(int(user_id), [])]

    def mark_push_subscription_success(self, subscription_id: int) -> None:
        with self._lock:
            self.marked_success.append(int(subscription_id))

    def delete_push_subscription(self, user_id: int, endpoint: str) -> bool:
        with self._lock:
            self.deleted_subs.append((int(user_id), endpoint))
            rows = self.subs.get(int(user_id), [])
            new_rows = [s for s in rows if s["endpoint"] != endpoint]
            changed = len(new_rows) != len(rows)
            self.subs[int(user_id)] = new_rows
            return changed


def test_is_triggered_above_below_equality_and_invalid() -> None:
    assert is_triggered("above", 4000.0, 4005.0) is True
    assert is_triggered("above", 4000.0, 4000.0) is True   # exact equality
    assert is_triggered("above", 4000.0, 3999.99) is False

    assert is_triggered("below", 4000.0, 3990.0) is True
    assert is_triggered("below", 4000.0, 4000.0) is True   # exact equality
    assert is_triggered("below", 4000.0, 4000.01) is False

    assert is_triggered("above", 4000.0, float("nan")) is False
    assert is_triggered("below", 4000.0, float("inf")) is False
    assert is_triggered("below", 4000.0, float("-inf")) is False
    assert is_triggered("below", 4000.0, -5.0) is False
    assert is_triggered("below", 4000.0, 0.0) is False
    assert is_triggered("invalid", 4000.0, 4000.0) is False


def test_build_payload_shape_and_no_user_pii() -> None:
    payload = build_payload("tcs.ns", "above", 4000.0, 4012.5, alert_id=42)
    assert set(payload.keys()) == {"title", "body", "url", "tag"}
    assert payload["url"] == "/stocks/TCS"
    assert payload["tag"] == "alert-42"
    assert "delayed" in payload["body"].lower()
    raw = json.dumps(payload).lower()
    assert "email" not in raw
    assert "user_id" not in raw
    assert "@" not in raw


def test_no_subscriptions_claims_without_sending_or_requeue() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    fake_redis.set("price:TCS", "4010.0")
    store = _FakeAlertStore(
        alerts=[{"id": 1, "user_id": 99, "symbol": "TCS", "direction": "above", "target_price": 4000.0}],
        subs={},
    )
    sent: list[Any] = []

    summary = run_once(store, fake_redis, lambda s, p, v: (sent.append((s, p)), "ok")[1], OPEN_TIME)
    assert summary["triggered"] == 1
    assert summary["no_subscriptions"] == 1
    assert summary["sent"] == 0
    assert summary["requeued"] == 0
    assert sent == []
    assert store.alerts[1]["status"] == "triggered"


def test_concurrent_claim_race_sends_only_once() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    fake_redis.set("price:RELIANCE", "1305.0")
    store = _FakeAlertStore(
        alerts=[{"id": 7, "user_id": 42, "symbol": "RELIANCE", "direction": "above", "target_price": 1300.0}],
        subs={42: [{"id": 1, "endpoint": "https://push.example/1", "p256dh": "p", "auth": "a"}]},
    )

    # Synchronize right before the atomic claim UPDATE so both workers saw the
    # alert as 'active' during list_active_alerts() and genuinely race to claim it.
    claim_barrier = threading.Barrier(2)
    orig_claim = store.claim_alert

    def _racing_claim(
        alert_id: int,
        triggered_price: float,
        triggered_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        claim_barrier.wait(timeout=5)
        return orig_claim(alert_id, triggered_price, triggered_at)

    store.claim_alert = _racing_claim  # type: ignore[method-assign]

    sent_lock = threading.Lock()
    sent_count = 0

    def _sender(_sub: dict[str, Any], payload: dict[str, Any], _vapid: Any):
        nonlocal sent_count
        assert "42" not in json.dumps(payload)
        with sent_lock:
            sent_count += 1
        return "ok"

    results: list[dict[str, int]] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            results.append(run_once(store, fake_redis, _sender, OPEN_TIME))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert errors == []
    assert sent_count == 1
    assert sum(r["triggered"] for r in results) == 1
    assert sum(r["skipped_claimed"] for r in results) == 1
    assert store.alerts[7]["status"] == "triggered"


def test_410_gone_deletes_expired_subscription() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    fake_redis.set("price:INFY", "1750.0")
    store = _FakeAlertStore(
        alerts=[{"id": 3, "user_id": 5, "symbol": "INFY", "direction": "below", "target_price": 1800.0}],
        subs={
            5: [
                {"id": 10, "endpoint": "https://push.example/gone", "p256dh": "p1", "auth": "a1"},
                {"id": 11, "endpoint": "https://push.example/live", "p256dh": "p2", "auth": "a2"},
            ]
        },
    )

    def _sender(sub: dict[str, Any], _payload: dict[str, Any], _vapid: Any):
        return "gone" if sub["id"] == 10 else "ok"

    summary = run_once(store, fake_redis, _sender, OPEN_TIME)
    assert summary["sent"] == 1
    assert summary["removed"] == 1
    assert summary["requeued"] == 0
    assert store.deleted_subs == [(5, "https://push.example/gone")]
    assert [s["id"] for s in store.subs[5]] == [11]
    assert store.marked_success == [11]


def test_retry_path_requeues_until_max_attempts() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    fake_redis.set("price:TCS", "4100.0")
    store = _FakeAlertStore(
        alerts=[{"id": 9, "user_id": 1, "symbol": "TCS", "direction": "above", "target_price": 4000.0}],
        subs={1: [{"id": 20, "endpoint": "https://push.example/flaky", "p256dh": "p", "auth": "a"}]},
    )

    # Attempts 1 and 2 fail retryably -> re-queued back to active.
    for expected_attempts in (1, 2):
        summary = run_once(store, fake_redis, lambda s, p, v: "retryable", OPEN_TIME)
        assert summary["requeued"] == 1
        assert store.alerts[9]["status"] == "active"
        assert store.alerts[9]["attempts"] == expected_attempts

    # Attempt 3 fails -> stays triggered (max attempts reached).
    final = run_once(store, fake_redis, lambda s, p, v: "failed", OPEN_TIME)
    assert final["requeued"] == 0
    assert store.alerts[9]["status"] == "triggered"
    assert store.alerts[9]["attempts"] == MAX_ALERT_ATTEMPTS


def test_market_closed_does_nothing() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    fake_redis.set("price:TCS", "4100.0")
    store = _FakeAlertStore(
        alerts=[{"id": 1, "user_id": 1, "symbol": "TCS", "direction": "above", "target_price": 4000.0}],
        subs={1: [{"id": 1, "endpoint": "https://push.example/1", "p256dh": "p", "auth": "a"}]},
    )
    called = False

    def _sender(_s, _p, _v):
        nonlocal called
        called = True
        return "ok"

    summary = run_once(store, fake_redis, _sender, CLOSED_TIME, market_hours_only=True)
    assert summary["checked"] == 0
    assert summary["triggered"] == 0
    assert store.list_active_calls == 0
    assert called is False


def test_missing_price_logged_once_and_skips(caplog: pytest.LogCaptureFixture) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    store = _FakeAlertStore(
        alerts=[{"id": 1, "user_id": 1, "symbol": "HDFCBANK", "direction": "above", "target_price": 1700.0}],
        subs={1: [{"id": 1, "endpoint": "https://push.example/1", "p256dh": "p", "auth": "a"}]},
    )
    logged: set[str] = set()

    with caplog.at_level(logging.INFO, logger="src.alerts.worker"):
        s1 = run_once(store, fake_redis, lambda s, p, v: "ok", OPEN_TIME, missing_logged=logged)
        s2 = run_once(store, fake_redis, lambda s, p, v: "ok", OPEN_TIME, missing_logged=logged)

    assert s1["missing_price"] == 1
    assert s2["missing_price"] == 1
    missing_msgs = [r for r in caplog.records if "no fresh price for HDFCBANK" in r.message]
    assert len(missing_msgs) == 1


def test_sender_classify_error() -> None:
    def _http_err(code: int) -> Exception:
        err = Exception(f"HTTP {code}")
        err.response = types.SimpleNamespace(status_code=code)  # type: ignore[attr-defined]
        return err

    assert sender_mod.classify_error(_http_err(404)) == "gone"
    assert sender_mod.classify_error(_http_err(410)) == "gone"
    assert sender_mod.classify_error(_http_err(429)) == "retryable"
    assert sender_mod.classify_error(_http_err(500)) == "retryable"
    assert sender_mod.classify_error(_http_err(503)) == "retryable"
    assert sender_mod.classify_error(ConnectionError("reset")) == "retryable"
    assert sender_mod.classify_error(TimeoutError("timed out")) == "retryable"
    assert sender_mod.classify_error(_http_err(400)) == "failed"
    assert sender_mod.classify_error(_http_err(403)) == "failed"
