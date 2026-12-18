"""
tests/test_api_analysis.py

Tests for POST /api/v1/analysis/generate and GET /api/v1/analysis/status/{task_id}
using fakeredis and monkeypatched analyze_symbol.
"""

from __future__ import annotations

import types
import uuid
from collections.abc import Generator
from datetime import date, datetime, timezone
from decimal import Decimal

import fakeredis
import pandas as pd
import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

from config.settings import API_PREFIX, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app
from src.api.services.analysis_service import AnalysisService


class _FakeAnalysisStore:
    def __init__(
        self,
        *,
        signals_by_symbol: dict[str, pd.DataFrame] | None = None,
        analysis_by_symbol: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self._signals = signals_by_symbol or {}
        self._analysis = analysis_by_symbol or {}
        self.closed = False

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        key = str(symbol).upper() if symbol else ""
        return self._signals.get(key, pd.DataFrame())

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        key = str(symbol).upper() if symbol else ""
        return self._analysis.get(key, pd.DataFrame())

    def get_latest_ok_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        df = self.get_latest_analysis(symbol)
        if df.empty or "status" not in df.columns:
            return pd.DataFrame()
        ok_df = df[df["status"].astype(str).str.lower() == "ok"]
        if ok_df.empty:
            return pd.DataFrame()
        sort_cols = [c for c in ("trade_date", "created_at") if c in ok_df.columns]
        if sort_cols:
            ok_df = ok_df.sort_values(sort_cols, ascending=False)
        return ok_df.head(1).reset_index(drop=True)

    def upsert_analysis(self, row: dict) -> int:
        sym = str(row["symbol"]).upper()
        self._analysis[sym] = pd.DataFrame([row])
        return 1

    def close(self) -> None:
        self.closed = True


def _signal_df(symbol: str, trade_date: date = date(2026, 12, 18)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "trade_date": trade_date,
                "horizon_days": SIGNAL_HORIZON_DAYS,
                "signal": "BUY",
                "confidence": Decimal("0.75"),
            }
        ]
    )


def _analysis_ok_df(symbol: str, trade_date: date = date(2026, 12, 18)) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "trade_date": trade_date,
                "prompt_version": "v1",
                "model": "gemini-3.5-flash-lite",
                "status": "ok",
                "stance": "BUY",
                "confidence_pct": Decimal("75.0"),
                "macro_context": "Macro steady.",
                "company_developments": "Q3 guidance raised.",
                "risk_adjusted_view": "Constructive setup.",
                "key_risks": ["FX volatility"],
                "cited_articles": [],
                "disclaimer": SEBI_DISCLAIMER,
                "created_at": datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc),
            }
        ]
    )


def _build_client(
    fake_redis: fakeredis.FakeRedis,
    fake_store: _FakeAnalysisStore,
    now_holder: list[float],
) -> TestClient:
    app = create_app(
        redis_client_factory=lambda: fake_redis,
        rate_limit_clock=lambda: now_holder[0],
        store_factory=lambda: fake_store,
    )

    def _override_store() -> Generator[_FakeAnalysisStore, None, None]:
        try:
            yield fake_store
        finally:
            fake_store.close()

    app.dependency_overrides[get_store] = _override_store
    return TestClient(app)


def test_generate_and_status_queued_running_done_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    signal_date = date(2026, 12, 18)
    fake_store = _FakeAnalysisStore(
        signals_by_symbol={"INFY": _signal_df("INFY", signal_date)},
    )

    seen_calls: list[tuple[str, str]] = []
    status_history: list[str] = []

    orig_hset = fake_redis.hset

    def _spy_hset(name, key=None, value=None, mapping=None, items=None):
        if str(name).startswith("analysis_task:") and mapping and "status" in mapping:
            status_history.append(mapping["status"])
        return orig_hset(name, key=key, value=value, mapping=mapping, items=items)

    monkeypatch.setattr(fake_redis, "hset", _spy_hset)

    def _fake_analyze(symbol: str, ds: str, *, store=None, cache=None, **kwargs):
        seen_calls.append((symbol, ds))
        fake_store._analysis[symbol] = _analysis_ok_df(symbol, date.fromisoformat(ds))
        return types.SimpleNamespace(status="ok", errors=[])

    monkeypatch.setattr("src.llm.analysis_chain.analyze_symbol", _fake_analyze)

    client = _build_client(fake_redis, fake_store, now)

    gen_resp = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "infy.ns"})
    assert gen_resp.status_code == 202
    gen_body = gen_resp.json()
    task_id = gen_body["task_id"]
    assert uuid.UUID(task_id).version == 4
    assert gen_body["status"] == "queued"

    # Worker executed via TestClient BackgroundTasks -> queued -> running -> done
    assert status_history == ["queued", "running", "done"]
    assert seen_calls == [("INFY", "2026-12-18")]

    status_resp = client.get(f"{API_PREFIX}/analysis/status/{task_id}")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["task_id"] == task_id
    assert status_body["symbol"] == "INFY"
    assert status_body["status"] == "done"
    assert status_body["error"] is None
    assert status_body["result"] is not None
    assert status_body["result"]["stance"] == "BUY"
    assert status_body["created_at"] is not None
    assert status_body["updated_at"] is not None
    assert 0 < fake_redis.ttl(f"analysis_task:{task_id}") <= 3600


def test_generate_failure_budget_exhausted_and_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    fake_store = _FakeAnalysisStore(
        signals_by_symbol={
            "TCS": _signal_df("TCS"),
            "WIPRO": _signal_df("WIPRO"),
        }
    )
    client = _build_client(fake_redis, fake_store, now)

    # 1) Daily budget exhausted -> task ends failed with clear message
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            status="skipped", errors=["daily_call_cap_reached"]
        ),
    )
    r1 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "TCS"})
    assert r1.status_code == 202
    s1 = client.get(f"{API_PREFIX}/analysis/status/{r1.json()['task_id']}").json()
    assert s1["status"] == "failed"
    assert s1["result"] is None
    assert "budget" in s1["error"].lower()

    # 2) Unexpected exception -> short error, no stack trace
    def _boom(*_args, **_kwargs):
        raise RuntimeError("API timeout")

    monkeypatch.setattr("src.llm.analysis_chain.analyze_symbol", _boom)
    r2 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "WIPRO"})
    assert r2.status_code == 202
    s2 = client.get(f"{API_PREFIX}/analysis/status/{r2.json()['task_id']}").json()
    assert s2["status"] == "failed"
    assert s2["result"] is None
    assert "RuntimeError: API timeout" in s2["error"]
    assert "Traceback" not in s2["error"]


def test_generate_dedupe_returns_existing_task_id_and_runs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    fake_store = _FakeAnalysisStore(signals_by_symbol={"INFY": _signal_df("INFY")})

    llm_calls: list[str] = []
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda sym, *_args, **_kwargs: (
            llm_calls.append(sym) or types.SimpleNamespace(status="ok", errors=[])
        ),
    )

    service = AnalysisService(
        fake_store,
        fake_redis,
        redis_factory=lambda: fake_redis,
        store_factory=lambda: fake_store,
        clock=lambda: now[0],
    )
    bg = BackgroundTasks()

    first = service.enqueue_generation("INFY", client_id="user-1", background_tasks=bg)
    second = service.enqueue_generation("INFY", client_id="user-1", background_tasks=bg)

    assert first.task_id == second.task_id
    assert second.status == "queued"
    assert len(bg.tasks) == 1

    # Execute the single queued background task
    bg.tasks[0].func(*bg.tasks[0].args, **bg.tasks[0].kwargs)
    assert llm_calls == ["INFY"]


def test_status_unknown_id_and_generate_no_signal_return_404() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(fake_redis, _FakeAnalysisStore(), now)

    unknown = client.get(f"{API_PREFIX}/analysis/status/00000000-0000-4000-8000-000000000000")
    assert unknown.status_code == 404
    assert unknown.json()["code"] == 404

    no_sig = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "LTIM"})
    assert no_sig.status_code == 404
    assert no_sig.json() == {"error": "No signal for LTIM", "code": 404}


def test_generate_hourly_cap_of_5_per_client(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    symbols = ["INFY", "TCS", "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN"]
    fake_store = _FakeAnalysisStore(
        signals_by_symbol={sym: _signal_df(sym) for sym in symbols}
    )
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(status="ok", errors=[]),
    )

    client = _build_client(fake_redis, fake_store, now)

    for sym in symbols[:5]:
        resp = client.post(
            f"{API_PREFIX}/analysis/generate",
            json={"symbol": sym},
            headers={"X-API-Key": "alice"},
        )
        assert resp.status_code == 202

    # 6th call within the same hour hits the 5/hr cap -> 429
    blocked = client.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers={"X-API-Key": "alice"},
    )
    assert blocked.status_code == 429
    assert blocked.json()["code"] == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Different client is unaffected
    other = client.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers={"X-API-Key": "bob"},
    )
    assert other.status_code == 202

    # Next hour window resets Alice's cap (no sleep)
    now[0] += 3600.0
    after_hour = client.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers={"X-API-Key": "alice"},
    )
    assert after_hour.status_code == 202


def test_cached_ok_result_heals_prior_failed_db_row_and_preserves_dict_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    signal_date = date(2026, 12, 15)
    failed_row = pd.DataFrame(
        [
            {
                "symbol": "INFY",
                "trade_date": signal_date,
                "prompt_version": "v1",
                "status": "failed",
            }
        ]
    )
    fake_store = _FakeAnalysisStore(
        signals_by_symbol={"INFY": _signal_df("INFY", signal_date)},
        analysis_by_symbol={"INFY": failed_row},
    )

    cached_row = {
        "symbol": "INFY",
        "trade_date": signal_date.isoformat(),
        "prompt_version": "v1",
        "model": "gemini-3.5-flash-lite",
        "status": "ok",
        "stance": "HOLD",
        "confidence_pct": 68.0,
        "macro_context": "Macro neutral.",
        "company_developments": "Deal pipeline steady.",
        "risk_adjusted_view": "Balanced.",
        "key_risks": ["IT spend slowdown"],
        "cited_articles": {"A1": "https://example.com/infy"},
        "disclaimer": SEBI_DISCLAIMER,
        "input_hash": "abc",
        "tokens_in": 0,
        "tokens_out": 0,
        "errors": [],
    }
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            status="ok",
            cached=True,
            errors=[],
            to_row=lambda: cached_row,
        ),
    )

    client = _build_client(fake_redis, fake_store, now)
    gen = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"})
    assert gen.status_code == 202

    status_resp = client.get(f"{API_PREFIX}/analysis/status/{gen.json()['task_id']}")
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["status"] == "done"
    assert body["result"] is not None
    assert body["result"]["stance"] == "HOLD"
    assert body["result"]["cited_articles"] == {"A1": "https://example.com/infy"}
