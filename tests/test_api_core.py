"""
tests/test_api_core.py

Core FastAPI skeleton tests for Step 3.1: health check, uniform JSON error
responses (404, 422, 500), symbol validation (path & Pydantic), and CORS.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, Query
from fastapi.testclient import TestClient
import pytest
from pydantic import BaseModel

from config import settings
from config.settings import API_PREFIX
from src.api.deps import get_store, get_valid_symbol
from src.api.main import create_app
from src.api.schemas import SymbolStr
from src.database import mongo_store, postgres, redis_cache
from src.database.data_store import DataStore


class _BodyIn(BaseModel):
    symbol: SymbolStr


class _DummyStore:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.closed = False

    def check_connection(self) -> dict:
        return self._payload

    def close(self) -> None:
        self.closed = True


def _make_override(store: _DummyStore):
    def _override() -> Generator[_DummyStore, None, None]:
        try:
            yield store
        finally:
            store.close()

    return _override


def test_health_ok_and_closes_store() -> None:
    app = create_app()
    fake_store = _DummyStore(
        {
            "postgres": {"server_version": "PostgreSQL 16.4", "timescaledb_installed": True},
            "mongodb": {"status": "connected", "server_version": "7.0.14"},
            "redis": {"status": "connected", "redis_version": "7.4.1"},
        }
    )
    app.dependency_overrides[get_store] = _make_override(fake_store)

    client = TestClient(app)
    resp = client.get(f"{API_PREFIX}/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["services"]["postgres"]["status"] == "up"
    assert body["services"]["mongodb"]["status"] == "up"
    assert body["services"]["redis"]["status"] == "up"
    assert fake_store.closed is True


def test_health_reports_redis_down_still_returns_200() -> None:
    app = create_app()
    fake_store = _DummyStore(
        {
            "postgres": {"server_version": "PostgreSQL 16.4"},
            "mongodb": {"status": "connected"},
            "redis": {"status": "disconnected", "redis_version": None},
        }
    )
    app.dependency_overrides[get_store] = _make_override(fake_store)

    client = TestClient(app)
    resp = client.get(f"{API_PREFIX}/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["services"]["redis"]["status"] == "down"
    assert body["services"]["postgres"]["status"] == "up"
    assert body["services"]["mongodb"]["status"] == "up"


def test_unknown_path_returns_json_404() -> None:
    app = create_app()
    client = TestClient(app)

    resp = client.get("/nope")
    assert resp.status_code == 404
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == {"error": "Not Found", "code": 404}


def test_bad_symbol_returns_clean_404_and_422_json() -> None:
    app = create_app()

    @app.get("/_test/path/{symbol}")
    def _by_path(sym: str = Depends(get_valid_symbol)) -> dict:
        return {"symbol": sym}

    @app.get("/_test/query")
    def _by_query(symbol: Annotated[SymbolStr, Query(...)]) -> dict:
        return {"symbol": symbol}

    @app.post("/_test/body")
    def _by_body(payload: _BodyIn) -> dict:
        return {"symbol": payload.symbol}

    client = TestClient(app)

    # Valid symbol normalization (.NS stripped, uppercased)
    assert client.get("/_test/path/reliance.ns").json() == {"symbol": "RELIANCE"}
    assert client.get("/_test/query?symbol=tcs.ns").json() == {"symbol": "TCS"}
    assert client.post("/_test/body", json={"symbol": " infy.ns "}).json() == {"symbol": "INFY"}

    # Bad symbol via path dependency -> 404 StockNotFound
    resp_404 = client.get("/_test/path/xyzz.ns")
    assert resp_404.status_code == 404
    assert resp_404.headers["content-type"].startswith("application/json")
    assert resp_404.json() == {"error": "Stock XYZZ not found", "code": 404}

    # Bad symbol via query SymbolStr -> 422 readable JSON
    resp_q_422 = client.get("/_test/query?symbol=XYZZ")
    assert resp_q_422.status_code == 422
    assert resp_q_422.headers["content-type"].startswith("application/json")
    q_body = resp_q_422.json()
    assert q_body["code"] == 422
    assert isinstance(q_body["error"], str) and "XYZZ" in q_body["error"]

    # Bad symbol via body SymbolStr -> 422 readable JSON
    resp_b_422 = client.post("/_test/body", json={"symbol": "BADTICKER"})
    assert resp_b_422.status_code == 422
    assert resp_b_422.headers["content-type"].startswith("application/json")
    b_body = resp_b_422.json()
    assert b_body["code"] == 422
    assert "BADTICKER" in b_body["error"]


def test_forced_exception_returns_500_json_without_stacktrace() -> None:
    app = create_app()

    @app.get("/_test/boom")
    def _boom() -> dict:
        raise RuntimeError("sensitive internal detail should never leak")

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/_test/boom")

    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == {"error": "Internal server error", "code": 500}
    assert "sensitive internal detail" not in resp.text
    assert "Traceback" not in resp.text


def test_cors_allows_localhost_origin() -> None:
    app = create_app()
    fake_store = _DummyStore(
        {
            "postgres": {"server_version": "PostgreSQL 16.4"},
            "mongodb": {"status": "connected"},
            "redis": {"status": "connected"},
        }
    )
    app.dependency_overrides[get_store] = _make_override(fake_store)

    client = TestClient(app)
    resp = client.get(f"{API_PREFIX}/health", headers={"Origin": "http://localhost:3000"})

    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_health_returns_degraded_200_when_postgres_check_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeEngine:
        def dispose(self) -> None:
            pass

    def _pg_boom() -> dict:
        raise RuntimeError("could not connect to server: Connection refused")

    monkeypatch.setattr(postgres, "get_engine", lambda: _FakeEngine())
    monkeypatch.setattr(postgres, "check_connection", _pg_boom)
    monkeypatch.setattr(
        mongo_store,
        "check_connection",
        lambda: {"status": "connected", "server_version": "7.0.14"},
    )
    monkeypatch.setattr(
        redis_cache,
        "check_connection",
        lambda: {"status": "connected", "redis_version": "7.4.1"},
    )

    monkeypatch.setattr(settings, "JWT_SECRET", "test-secret-" + "x" * 32)
    store = DataStore(engine=_FakeEngine())  # type: ignore[arg-type]
    app = create_app()
    app.dependency_overrides[get_store] = lambda: store

    with TestClient(app) as client:
        resp = client.get(f"{API_PREFIX}/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["services"]["postgres"]["status"] == "down"
    assert "Connection refused" in body["services"]["postgres"]["details"]["error"]
    assert body["services"]["mongodb"]["status"] == "up"
    assert body["services"]["redis"]["status"] == "up"


def test_get_store_does_not_dispose_shared_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeEngine:
        def __init__(self) -> None:
            self.dispose_calls = 0

        def dispose(self) -> None:
            self.dispose_calls += 1

    fake_engine = _FakeEngine()
    monkeypatch.setattr(postgres, "get_engine", lambda: fake_engine)

    gen = get_store()
    store = next(gen)
    assert store._engine is fake_engine
    with pytest.raises(StopIteration):
        next(gen)
    assert fake_engine.dispose_calls == 0

    monkeypatch.setattr(settings, "JWT_SECRET", "test-secret-" + "x" * 32)
    with TestClient(create_app()):
        pass
    assert fake_engine.dispose_calls == 1


def test_lifespan_refuses_to_start_without_jwt_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", "")
    with pytest.raises(ValueError, match="JWT_SECRET must be set and at least 32 characters"):
        with TestClient(create_app()):
            pass
