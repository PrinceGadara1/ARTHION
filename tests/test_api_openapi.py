"""
tests/test_api_openapi.py

OpenAPI contract tests: every route is under /api/v1, carries summary,
description, tags, typed success schema, and 404/422/429 JSON error schemas,
and no route returns HTML on error.
"""

from __future__ import annotations

from collections.abc import Generator

import fakeredis
import pandas as pd
from fastapi.testclient import TestClient

from config.settings import API_PREFIX
from src.api.deps import get_store
from src.api.main import create_app


class _EmptyStore:
    def get_latest_closes(self, symbols=None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_ohlcv(self, symbols, start=None, end=None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_recent_ohlcv(self, symbol: str, limit: int) -> pd.DataFrame:
        return pd.DataFrame()

    def get_fundamentals(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_indicators(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_latest_ok_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_news_by_ticker(self, ticker: str, limit: int = 50, since=None) -> list:
        return []

    def get_latest_nifty_prediction(self, trade_date=None) -> pd.DataFrame:
        return pd.DataFrame()

    def close(self) -> None:
        pass


def _build_client() -> TestClient:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(redis_client_factory=lambda: fake_redis)

    def _override() -> Generator[_EmptyStore, None, None]:
        yield _EmptyStore()

    app.dependency_overrides[get_store] = _override
    return TestClient(app, raise_server_exceptions=False)


def test_openapi_all_routes_under_prefix_with_metadata_and_error_responses() -> None:
    client = _build_client()
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()

    paths = schema.get("paths", {})
    assert paths, "OpenAPI paths must not be empty"

    for path, methods in paths.items():
        assert path.startswith(f"{API_PREFIX}/"), f"Route outside {API_PREFIX}: {path}"
        for method, op in methods.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            label = f"{method.upper()} {path}"
            assert op.get("summary"), f"Missing summary on {label}"
            assert op.get("description"), f"Missing description on {label}"
            assert op.get("tags"), f"Missing tags on {label}"

            responses = op.get("responses", {})
            success_codes = [c for c in responses if c in ("200", "201", "202", "204")]
            assert success_codes, f"Missing 2xx success response on {label}"
            for sc in success_codes:
                if sc == "204":
                    continue
                json_content = responses[sc].get("content", {}).get("application/json", {})
                assert json_content.get("schema"), f"Missing response_model schema for {sc} on {label}"

            for err_code in ("404", "422", "429"):
                assert err_code in responses, f"Missing {err_code} response doc on {label}"
                err_json = responses[err_code].get("content", {}).get("application/json", {})
                assert err_json.get("schema"), f"Missing JSON schema for {err_code} on {label}"


def test_no_route_returns_html_for_errors() -> None:
    client = _build_client()

    error_requests = [
        ("GET", "/nope"),
        ("GET", f"{API_PREFIX}/nope"),
        ("GET", f"{API_PREFIX}/stocks/XYZZ"),
        ("GET", f"{API_PREFIX}/stocks/XYZZ/ohlcv"),
        ("GET", f"{API_PREFIX}/stocks/RELIANCE/ohlcv?interval=hourly"),
        ("GET", f"{API_PREFIX}/stocks/RELIANCE?days=9999"),
        ("GET", f"{API_PREFIX}/stocks/XYZZ/signal"),
        ("GET", f"{API_PREFIX}/stocks/JIOFIN/signal"),
        ("GET", f"{API_PREFIX}/stocks/XYZZ/news"),
        ("GET", f"{API_PREFIX}/stocks/TCS/news?limit=500"),
        ("GET", f"{API_PREFIX}/nifty/prediction"),
        ("GET", f"{API_PREFIX}/screener?min_signal=STRONGBUY"),
        ("GET", f"{API_PREFIX}/screener?sector=Crypto"),
        ("POST", f"{API_PREFIX}/analysis/generate", {"symbol": "XYZZ"}),
        ("POST", f"{API_PREFIX}/analysis/generate", {"symbol": "JIOFIN"}),
        ("GET", f"{API_PREFIX}/analysis/status/unknown-task-id"),
    ]

    for item in error_requests:
        method, url = item[0], item[1]
        if method == "POST":
            resp = client.post(url, json=item[2])
        else:
            resp = client.get(url)
        assert resp.status_code >= 400, f"Expected error status for {method} {url}, got {resp.status_code}"
        ctype = resp.headers.get("content-type", "")
        assert ctype.startswith("application/json"), f"Non-JSON error for {method} {url}: {ctype}"
        assert "<html" not in resp.text.lower()
        body = resp.json()
        assert isinstance(body.get("error"), str)
        assert body.get("code") == resp.status_code
