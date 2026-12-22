"""
tests/test_api_push.py

Offline FastAPI tests for Web Push subscription, VAPID public key, and test
notification endpoints (B8) using a fake store and fakeredis.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from typing import Any

import fakeredis
from fastapi.testclient import TestClient
import pytest

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app
from src.api.routers import auth as auth_router_mod
from src.api.routers import push as push_router_mod

_TEST_SECRET = "p" * 48
_TEST_VAPID_PUB = "BTestPublicKeyForUnitTestsOnly"
_TEST_VAPID_PRIV = "SecretPrivateKeyNeverReturned"


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakePushStore:
    def __init__(self) -> None:
        self._next_user_id = 1
        self._next_sub_id = 1
        self._users: dict[int, dict[str, Any]] = {}
        self._users_by_email: dict[str, int] = {}
        self._subs_by_endpoint: dict[str, dict[str, Any]] = {}

    def create_user(self, email: str, password_hash: str) -> dict[str, Any] | None:
        clean = email.strip().lower()
        if clean in self._users_by_email:
            return None
        row = {
            "id": self._next_user_id,
            "email": clean,
            "password_hash": password_hash,
            "tier": "free",
            "is_active": True,
            "created_at": datetime.now(timezone.utc),
        }
        self._users[self._next_user_id] = row
        self._users_by_email[clean] = self._next_user_id
        self._next_user_id += 1
        return dict(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        uid = self._users_by_email.get(email.strip().lower())
        return dict(self._users[uid]) if uid is not None else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    def list_push_subscriptions(self, user_id: int) -> list[dict[str, Any]]:
        rows = [
            dict(r)
            for r in self._subs_by_endpoint.values()
            if r["user_id"] == int(user_id)
        ]
        return sorted(rows, key=lambda r: (r["created_at"], r["id"]))

    def upsert_push_subscription(
        self,
        user_id: int,
        endpoint: str,
        p256dh: str,
        auth: str,
        user_agent: str | None = None,
    ) -> dict[str, Any]:
        existing = self._subs_by_endpoint.get(endpoint)
        if existing is not None:
            existing["user_id"] = int(user_id)
            existing["p256dh"] = p256dh
            existing["auth"] = auth
            existing["user_agent"] = user_agent
            existing["last_success_at"] = None
            return dict(existing)
        row = {
            "id": self._next_sub_id,
            "user_id": int(user_id),
            "endpoint": endpoint,
            "p256dh": p256dh,
            "auth": auth,
            "user_agent": user_agent,
            "created_at": datetime.now(timezone.utc),
            "last_success_at": None,
        }
        self._subs_by_endpoint[endpoint] = row
        self._next_sub_id += 1
        return dict(row)

    def delete_push_subscription(self, user_id: int, endpoint: str) -> bool:
        row = self._subs_by_endpoint.get(endpoint)
        if row is None or row["user_id"] != int(user_id):
            return False
        del self._subs_by_endpoint[endpoint]
        return True

    def mark_push_subscription_success(self, subscription_id: int) -> None:
        for row in self._subs_by_endpoint.values():
            if row["id"] == int(subscription_id):
                row["last_success_at"] = datetime.now(timezone.utc)
                break

    def close(self) -> None:
        pass


@pytest.fixture
def push_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)
    monkeypatch.setattr(settings, "JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", 4)
    monkeypatch.setattr(settings, "VAPID_PUBLIC_KEY", _TEST_VAPID_PUB)
    monkeypatch.setattr(settings, "VAPID_PRIVATE_KEY", _TEST_VAPID_PRIV)
    monkeypatch.setattr(settings, "PUSH_MAX_SUBSCRIPTIONS_PER_USER", 5)
    monkeypatch.setattr(settings, "PUSH_TEST_RATE_LIMIT_PER_HOUR", 3)
    monkeypatch.setattr(auth_router_mod, "_dummy_password_hash", None)

    store = _FakePushStore()
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    clock = _FakeClock()

    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=clock,
    )

    def _override_store() -> Generator[_FakePushStore, None, None]:
        yield store

    app.dependency_overrides[get_store] = _override_store
    client = TestClient(app)
    return client, store, clock


def _auth_header(client: TestClient, email: str, password: str = "Passw0rd!x") -> dict[str, str]:
    assert client.post(
        f"{API_PREFIX}/auth/register",
        json={"email": email, "password": password},
    ).status_code == 201
    tok = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": email, "password": password},
    )
    assert tok.status_code == 200
    return {"Authorization": f"Bearer {tok.json()['access_token']}"}


def _sub_payload(endpoint: str, p256dh: str = "pub-key-1", auth: str = "auth-1") -> dict[str, Any]:
    return {"endpoint": endpoint, "keys": {"p256dh": p256dh, "auth": auth}}


def test_public_key_is_public_and_hides_private_key(push_env, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _store, _clock = push_env

    resp = client.get(f"{API_PREFIX}/push/public-key")
    assert resp.status_code == 200
    assert resp.json() == {"public_key": _TEST_VAPID_PUB}
    assert _TEST_VAPID_PRIV not in resp.text

    monkeypatch.setattr(settings, "VAPID_PUBLIC_KEY", "")
    missing = client.get(f"{API_PREFIX}/push/public-key")
    assert missing.status_code == 503


def test_push_endpoints_require_auth(push_env) -> None:
    client, _store, _clock = push_env
    endpoint = "https://fcm.googleapis.com/fcm/send/abc"

    assert (
        client.post(f"{API_PREFIX}/push/subscribe", json=_sub_payload(endpoint)).status_code
        == 401
    )
    assert (
        client.request("DELETE", f"{API_PREFIX}/push/subscribe", json={"endpoint": endpoint}).status_code
        == 401
    )
    assert client.post(f"{API_PREFIX}/push/test").status_code == 401


def test_subscription_upsert_is_idempotent_and_capped(push_env) -> None:
    client, store, _clock = push_env
    alice = _auth_header(client, "alice@example.com")

    ep0 = "https://fcm.googleapis.com/fcm/send/ep0"
    r1 = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers={**alice, "User-Agent": "Browser-v1"},
        json=_sub_payload(ep0, p256dh="k1", auth="a1"),
    )
    assert r1.status_code == 200
    assert "p256dh" not in r1.json()
    assert "auth" not in r1.json()

    r2 = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers={**alice, "User-Agent": "Browser-v2"},
        json=_sub_payload(ep0, p256dh="k2", auth="a2"),
    )
    assert r2.status_code == 200
    assert r2.json()["id"] == r1.json()["id"]
    subs = store.list_push_subscriptions(1)
    assert len(subs) == 1
    assert subs[0]["p256dh"] == "k2"
    assert subs[0]["auth"] == "a2"
    assert subs[0]["user_agent"] == "Browser-v2"

    # Fill up to 5 subscriptions.
    for i in range(1, 5):
        resp = client.post(
            f"{API_PREFIX}/push/subscribe",
            headers=alice,
            json=_sub_payload(f"https://fcm.googleapis.com/fcm/send/ep{i}"),
        )
        assert resp.status_code == 200

    # Re-subscribing existing endpoint at cap stays allowed.
    refresh = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers=alice,
        json=_sub_payload(ep0, p256dh="k3", auth="a3"),
    )
    assert refresh.status_code == 200

    # 6th distinct endpoint rejected.
    overflow = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers=alice,
        json=_sub_payload("https://fcm.googleapis.com/fcm/send/ep5"),
    )
    assert overflow.status_code == 409


def test_subscription_ownership_transfers_on_conflict(push_env) -> None:
    """Amendment: shared browser endpoint transfers to the newly logged-in user."""
    client, store, _clock = push_env
    alice = _auth_header(client, "alice@example.com")
    bob = _auth_header(client, "bob@example.com")
    shared_endpoint = "https://fcm.googleapis.com/fcm/send/shared-browser"

    # User A subscribes endpoint E.
    r_a = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers=alice,
        json=_sub_payload(shared_endpoint, p256dh="alice-k", auth="alice-a"),
    )
    assert r_a.status_code == 200
    assert len(store.list_push_subscriptions(1)) == 1
    assert len(store.list_push_subscriptions(2)) == 0

    # User B subscribes the same endpoint E -> ownership moves to B only.
    r_b = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers=bob,
        json=_sub_payload(shared_endpoint, p256dh="bob-k", auth="bob-a"),
    )
    assert r_b.status_code == 200
    assert store.list_push_subscriptions(1) == []
    bob_subs = store.list_push_subscriptions(2)
    assert len(bob_subs) == 1
    assert bob_subs[0]["endpoint"] == shared_endpoint
    assert bob_subs[0]["p256dh"] == "bob-k"
    assert bob_subs[0]["auth"] == "bob-a"

    # User A's DELETE of E removes nothing (does not delete B's subscription).
    del_a = client.request(
        "DELETE",
        f"{API_PREFIX}/push/subscribe",
        headers=alice,
        json={"endpoint": shared_endpoint},
    )
    assert del_a.status_code == 204
    assert len(store.list_push_subscriptions(2)) == 1

    # User B's DELETE of E removes it cleanly.
    del_b = client.request(
        "DELETE",
        f"{API_PREFIX}/push/subscribe",
        headers=bob,
        json={"endpoint": shared_endpoint},
    )
    assert del_b.status_code == 204
    assert store.list_push_subscriptions(2) == []


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "http://fcm.googleapis.com/fcm/send/insecure",
        "not-a-url",
        "https://",
        "ftp://example.com/push",
        "https://example.com/has space",
    ],
)
def test_invalid_endpoints_rejected(push_env, bad_endpoint: str) -> None:
    client, _store, _clock = push_env
    alice = _auth_header(client, "alice@example.com")

    resp = client.post(
        f"{API_PREFIX}/push/subscribe",
        headers=alice,
        json=_sub_payload(bad_endpoint),
    )
    assert resp.status_code == 422


def test_push_test_rate_limit_and_expired_cleanup(
    push_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, store, _clock = push_env
    alice = _auth_header(client, "alice@example.com")
    bob = _auth_header(client, "bob@example.com")

    ep_ok = "https://fcm.googleapis.com/fcm/send/ok"
    ep_gone = "https://fcm.googleapis.com/fcm/send/gone"
    ep_bob = "https://fcm.googleapis.com/fcm/send/bob"

    client.post(f"{API_PREFIX}/push/subscribe", headers=alice, json=_sub_payload(ep_ok))
    client.post(f"{API_PREFIX}/push/subscribe", headers=alice, json=_sub_payload(ep_gone))
    client.post(f"{API_PREFIX}/push/subscribe", headers=bob, json=_sub_payload(ep_bob))

    sent_endpoints: list[str] = []

    class _FakeResp:
        status_code = 410

    class _FakeGoneError(Exception):
        response = _FakeResp()

    def _fake_send(sub: dict[str, Any], _payload: str) -> None:
        if sub["endpoint"] == ep_gone:
            raise _FakeGoneError("gone")
        sent_endpoints.append(sub["endpoint"])

    monkeypatch.setattr(push_router_mod, "_send_webpush", _fake_send)

    # First call delivers to ep_ok and removes expired ep_gone; never touches Bob's ep_bob.
    first = client.post(f"{API_PREFIX}/push/test", headers=alice)
    assert first.status_code == 200
    assert first.json() == {"sent": 1, "failed": 0, "removed": 1}
    assert sent_endpoints == [ep_ok]
    assert [s["endpoint"] for s in store.list_push_subscriptions(1)] == [ep_ok]
    assert store.list_push_subscriptions(1)[0]["last_success_at"] is not None

    # 2nd and 3rd calls succeed; 4th within the hour is rate-limited (429).
    assert client.post(f"{API_PREFIX}/push/test", headers=alice).status_code == 200
    assert client.post(f"{API_PREFIX}/push/test", headers=alice).status_code == 200
    fourth = client.post(f"{API_PREFIX}/push/test", headers=alice)
    assert fourth.status_code == 429
    assert fourth.headers.get("Retry-After") is not None
