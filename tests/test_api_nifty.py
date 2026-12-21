"""
tests/test_api_nifty.py

API tests for GET /api/v1/nifty/macro using FastAPI dependency_overrides
with fake stores and fakeredis.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, timedelta
from typing import Any

import fakeredis
import pandas as pd
from fastapi.testclient import TestClient

from config.settings import API_PREFIX, NIFTY_MACRO_CACHE_TTL, SEBI_DISCLAIMER
from src.api.deps import get_store
from src.api.main import create_app
from src.api.services.nifty_service import MACRO_CACHE_KEY


class _FakeMacroStore:
    def __init__(
        self,
        *,
        macro_df: pd.DataFrame | None = None,
        flows_df: pd.DataFrame | None = None,
    ) -> None:
        self._macro = macro_df if macro_df is not None else pd.DataFrame()
        self._flows = flows_df if flows_df is not None else pd.DataFrame()
        self.macro_calls = 0
        self.flows_calls = 0
        self.closed = False

    def get_macro(
        self,
        series: Any = None,
        start: Any = None,
        end: Any = None,
    ) -> pd.DataFrame:
        self.macro_calls += 1
        df = self._macro.copy()
        if df.empty or series is None:
            return df
        allowed = {str(s).upper() for s in series}
        return df[df["series"].astype(str).str.upper().isin(allowed)].reset_index(drop=True)

    def get_fii_dii(
        self,
        start: Any = None,
        end: Any = None,
    ) -> pd.DataFrame:
        self.flows_calls += 1
        return self._flows.copy()

    def close(self) -> None:
        self.closed = True


class _BrokenRedis:
    def get(self, key: str) -> Any:
        raise RuntimeError("redis down")

    def set(self, key: str, value: str, ex: int | None = None) -> Any:
        raise RuntimeError("redis down")


def _make_client(
    fake_store: _FakeMacroStore,
    redis_client: Any = None,
) -> tuple[TestClient, Any]:
    client_redis = redis_client if redis_client is not None else fakeredis.FakeRedis(decode_responses=True)
    app = create_app(redis_client_factory=lambda: client_redis)

    def _override() -> Generator[_FakeMacroStore, None, None]:
        try:
            yield fake_store
        finally:
            fake_store.close()

    app.dependency_overrides[get_store] = _override
    return TestClient(app), client_redis


def _build_macro_df(
    series_list: list[str],
    days: int = 35,
    start_date: date = date(2026, 11, 1),
) -> pd.DataFrame:
    bases = {
        "SPX": 7000.0,
        "INDIAVIX": 14.0,
        "USDINR": 91.5,
        "BRENT": 80.0,
    }
    rows: list[dict[str, Any]] = []
    for key in series_list:
        base = bases.get(key, 100.0)
        for i in range(days):
            rows.append(
                {
                    "series": key,
                    "trade_date": start_date + timedelta(days=i),
                    "close": base + i * 0.5,
                }
            )
    return pd.DataFrame(rows)


def _build_flows_df(
    days: int = 12,
    start_date: date = date(2026, 11, 20),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i in range(days):
        rows.append(
            {
                "trade_date": start_date + timedelta(days=i),
                "fii_net": float((i + 1) * 100),  # 100 .. 1200
                "dii_net": float(-(i + 1) * 50),  # -50 .. -600
            }
        )
    return pd.DataFrame(rows)


def test_macro_all_series_present_and_windowed() -> None:
    store = _FakeMacroStore(
        macro_df=_build_macro_df(["SPX", "INDIAVIX", "USDINR", "BRENT"], days=35),
        flows_df=_build_flows_df(days=12),
    )
    client, _ = _make_client(store)

    resp = client.get(f"{API_PREFIX}/nifty/macro")
    assert resp.status_code == 200
    body = resp.json()

    assert body["disclaimer"] == SEBI_DISCLAIMER
    assert body["as_of"] == "2026-12-05"
    assert [c["key"] for c in body["cards"]] == ["SPX", "INDIAVIX", "USDINR", "BRENT"]
    assert [c["label"] for c in body["cards"]] == [
        "S&P 500",
        "India VIX",
        "USD/INR",
        "Brent crude",
    ]
    assert [c["unit"] for c in body["cards"]] == ["pts", "%", "INR", "USD/bbl"]

    spx = body["cards"][0]
    assert len(spx["series"]) == 30
    assert spx["series"][0]["date"] == "2026-11-06"
    assert spx["series"][-1]["date"] == "2026-12-05"
    assert spx["latest"] == 7017.0
    assert spx["prev"] == 7016.5
    assert spx["change"] == 0.5
    assert spx["change_pct"] == round((0.5 / 7016.5) * 100.0, 4)


def test_macro_missing_series_is_omitted_never_faked() -> None:
    store = _FakeMacroStore(
        macro_df=_build_macro_df(["SPX", "INDIAVIX", "USDINR"], days=5),
        flows_df=pd.DataFrame(),
    )
    client, _ = _make_client(store)

    resp = client.get(f"{API_PREFIX}/nifty/macro")
    assert resp.status_code == 200
    body = resp.json()

    assert [c["key"] for c in body["cards"]] == ["SPX", "INDIAVIX", "USDINR"]
    assert all(c["key"] != "BRENT" for c in body["cards"])
    assert body["flows"] == []
    assert body["flows_summary"] == {"fii_net_5d": None, "dii_net_5d": None}


def test_macro_null_closes_are_skipped_not_zeroed() -> None:
    macro_df = pd.DataFrame(
        [
            {"series": "SPX", "trade_date": date(2026, 12, 1), "close": 100.0},
            {"series": "SPX", "trade_date": date(2026, 12, 2), "close": None},
            {"series": "SPX", "trade_date": date(2026, 12, 3), "close": float("nan")},
            {"series": "SPX", "trade_date": date(2026, 12, 4), "close": 105.0},
            {"series": "BRENT", "trade_date": date(2026, 12, 1), "close": None},
            {"series": "USDINR", "trade_date": date(2026, 12, 4), "close": 92.25},
        ]
    )
    store = _FakeMacroStore(macro_df=macro_df, flows_df=pd.DataFrame())
    client, _ = _make_client(store)

    resp = client.get(f"{API_PREFIX}/nifty/macro")
    assert resp.status_code == 200
    cards = {c["key"]: c for c in resp.json()["cards"]}

    assert set(cards.keys()) == {"SPX", "USDINR"}
    spx = cards["SPX"]
    assert [p["date"] for p in spx["series"]] == ["2026-12-01", "2026-12-04"]
    assert [p["value"] for p in spx["series"]] == [100.0, 105.0]
    assert spx["latest"] == 105.0
    assert spx["prev"] == 100.0
    assert spx["change"] == 5.0
    assert spx["change_pct"] == 5.0

    # Single valid observation produces null prev/change/change_pct.
    usdinr = cards["USDINR"]
    assert usdinr["latest"] == 92.25
    assert usdinr["prev"] is None
    assert usdinr["change"] is None
    assert usdinr["change_pct"] is None


def test_macro_flows_summary_maths_and_null_handling() -> None:
    flows_df = _build_flows_df(days=12, start_date=date(2026, 11, 20))
    # Replace one fii_net inside the last 5 sessions with None to confirm nulls are ignored.
    flows_df.loc[flows_df.index[-2], "fii_net"] = None
    store = _FakeMacroStore(macro_df=pd.DataFrame(), flows_df=flows_df)
    client, _ = _make_client(store)

    resp = client.get(f"{API_PREFIX}/nifty/macro")
    assert resp.status_code == 200
    body = resp.json()

    assert body["cards"] == []
    assert len(body["flows"]) == 10
    assert body["flows"][0]["trade_date"] == "2026-11-22"
    assert body["flows"][-1]["trade_date"] == "2026-12-01"
    assert body["as_of"] == "2026-12-01"

    # Last 5 sessions: i=7,8,9,10,11 -> fii_net = 800, 900, 1000, None, 1200 -> 3900.0
    # dii_net = -400, -450, -500, -550, -600 -> -2500.0
    assert body["flows_summary"]["fii_net_5d"] == 3900.0
    assert body["flows_summary"]["dii_net_5d"] == -2500.0


def test_macro_empty_tables_return_200_with_empty_lists() -> None:
    store = _FakeMacroStore(macro_df=pd.DataFrame(), flows_df=pd.DataFrame())
    client, _ = _make_client(store)

    resp = client.get(f"{API_PREFIX}/nifty/macro")
    assert resp.status_code == 200
    body = resp.json()

    assert body == {
        "as_of": None,
        "cards": [],
        "flows": [],
        "flows_summary": {"fii_net_5d": None, "dii_net_5d": None},
        "disclaimer": SEBI_DISCLAIMER,
    }


def test_macro_caches_for_five_minutes_and_degrades_when_redis_fails() -> None:
    store = _FakeMacroStore(
        macro_df=_build_macro_df(["SPX"], days=3),
        flows_df=_build_flows_df(days=2),
    )
    client, fake_redis = _make_client(store)

    first = client.get(f"{API_PREFIX}/nifty/macro")
    second = client.get(f"{API_PREFIX}/nifty/macro")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert store.macro_calls == 1
    assert store.flows_calls == 1

    ttl = fake_redis.ttl(MACRO_CACHE_KEY)
    assert 0 < ttl <= NIFTY_MACRO_CACHE_TTL == 300

    # Redis outage must still serve HTTP 200 from the store.
    broken_store = _FakeMacroStore(
        macro_df=_build_macro_df(["SPX"], days=2),
        flows_df=pd.DataFrame(),
    )
    broken_client, _ = _make_client(broken_store, redis_client=_BrokenRedis())
    res = broken_client.get(f"{API_PREFIX}/nifty/macro")
    assert res.status_code == 200
    assert len(res.json()["cards"]) == 1


def test_macro_openapi_documents_example_and_unit() -> None:
    store = _FakeMacroStore()
    client, _ = _make_client(store)
    schema = client.get("/openapi.json").json()

    path_obj = schema["paths"][f"{API_PREFIX}/nifty/macro"]["get"]
    assert "INR crore" in path_obj["description"]
    model_schema = schema["components"]["schemas"]["NiftyMacroResponse"]
    assert "example" in model_schema
    assert len(model_schema["example"]["cards"]) == 4
