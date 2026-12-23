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

from config import settings
from config.settings import API_PREFIX, SEBI_DISCLAIMER, SIGNAL_HORIZON_DAYS
from src.api.deps import get_store
from src.api.main import create_app
from src.api.services.analysis_service import AnalysisService
from src.auth.tokens import create_access_token
from src.database.data_store import DataStore

_TEST_SECRET = "a" * 48


class _FakeAnalysisStore:
    def __init__(
        self,
        *,
        signals_by_symbol: dict[str, pd.DataFrame] | None = None,
        analysis_by_symbol: dict[str, pd.DataFrame] | None = None,
        users: dict[int, dict] | None = None,
    ) -> None:
        self._signals = signals_by_symbol or {}
        self._analysis = analysis_by_symbol or {}
        self._users = users or {
            1: {"id": 1, "email": "prem1@example.com", "tier": "premium", "is_active": True},
            2: {"id": 2, "email": "prem2@example.com", "tier": "premium", "is_active": True},
            3: {"id": 3, "email": "free@example.com", "tier": "free", "is_active": True},
        }
        self.closed = False

    def get_user_by_id(self, user_id: int) -> dict | None:
        row = self._users.get(int(user_id))
        return dict(row) if row is not None else None

    @staticmethod
    def _norm_sym(symbol: str | None) -> str:
        clean = str(symbol or "").strip().upper()
        if clean.endswith((".NS", ".BO")):
            clean = clean[:-3]
        return clean

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        key = self._norm_sym(symbol)
        return self._signals.get(key, pd.DataFrame())

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        key = self._norm_sym(symbol)
        df = self._analysis.get(key, pd.DataFrame())
        if df.empty:
            return df
        sort_cols = [c for c in ("trade_date", "created_at") if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ascending=False)
        return df.head(1).reset_index(drop=True)

    def get_analysis(
        self,
        symbol: str,
        trade_date: str | date | datetime,
        prompt_version: str | None = None,
    ) -> pd.DataFrame:
        key = self._norm_sym(symbol)
        if not key:
            return pd.DataFrame()
        df = self._analysis.get(key, pd.DataFrame())
        if df.empty:
            return pd.DataFrame()

        ts = pd.to_datetime(trade_date, errors="coerce")
        if pd.isna(ts):
            return pd.DataFrame()
        target_date = ts.date()

        trade_dates = pd.to_datetime(df["trade_date"], errors="coerce").dt.date
        filtered = df[trade_dates == target_date]
        if filtered.empty:
            return pd.DataFrame()

        if prompt_version is not None and str(prompt_version).strip():
            target_pv = str(prompt_version).strip()
            filtered = filtered[
                filtered["prompt_version"].fillna("").astype(str).str.strip() == target_pv
            ]
            if filtered.empty:
                return pd.DataFrame()

        if "created_at" in filtered.columns:
            filtered = filtered.sort_values("created_at", ascending=False)
        return filtered.head(1).reset_index(drop=True)

    def get_latest_ok_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        key = self._norm_sym(symbol)
        df = self._analysis.get(key, pd.DataFrame())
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
        sym = self._norm_sym(row["symbol"])
        row_copy = dict(row)
        row_copy["symbol"] = sym
        new_df = pd.DataFrame([row_copy])
        existing = self._analysis.get(sym)
        if existing is None or existing.empty:
            self._analysis[sym] = new_df
            return 1

        target_date = pd.to_datetime(row_copy["trade_date"]).date()
        target_pv = str(row_copy["prompt_version"]).strip()
        existing_dates = pd.to_datetime(existing["trade_date"], errors="coerce").dt.date
        existing_pvs = existing["prompt_version"].fillna("").astype(str).str.strip()
        same_key = (existing_dates == target_date) & (existing_pvs == target_pv)
        remaining = existing[~same_key]
        self._analysis[sym] = pd.concat([remaining, new_df], ignore_index=True)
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


def _auth_header(
    user_id: int = 1,
    tier: str = "premium",
    *,
    clock=None,
) -> dict[str, str]:
    token, _, _ = create_access_token(user_id, tier, clock=clock)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _set_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "JWT_SECRET", _TEST_SECRET)


def _build_client(
    fake_redis: fakeredis.FakeRedis,
    fake_store: _FakeAnalysisStore,
    now_holder: list[float],
    *,
    client_host: str = "testclient",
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
    return TestClient(app, client=(client_host, 50000))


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
    hdr = _auth_header(1, "premium", clock=lambda: now[0])

    gen_resp = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "infy.ns"}, headers=hdr)
    assert gen_resp.status_code == 202
    gen_body = gen_resp.json()
    task_id = gen_body["task_id"]
    assert uuid.UUID(task_id).version == 4
    assert gen_body["status"] == "queued"

    # Worker executed via TestClient BackgroundTasks -> queued -> running -> done
    assert status_history == ["queued", "running", "done"]
    assert seen_calls == [("INFY", "2026-12-18")]

    status_resp = client.get(f"{API_PREFIX}/analysis/status/{task_id}", headers=hdr)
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
            "HCLTECH": _signal_df("HCLTECH"),
        }
    )
    client = _build_client(fake_redis, fake_store, now)
    hdr = _auth_header(1, "premium", clock=lambda: now[0])

    # 1) Daily budget exhausted -> task ends failed with clear message
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            status="skipped", errors=["daily_call_cap_reached"]
        ),
    )
    r1 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "TCS"}, headers=hdr)
    assert r1.status_code == 202
    s1 = client.get(f"{API_PREFIX}/analysis/status/{r1.json()['task_id']}", headers=hdr).json()
    assert s1["status"] == "failed"
    assert s1["result"] is None
    assert "budget" in s1["error"].lower()

    # 2) Unexpected exception -> short error, no stack trace
    def _boom(*_args, **_kwargs):
        raise RuntimeError("API timeout")

    monkeypatch.setattr("src.llm.analysis_chain.analyze_symbol", _boom)
    r2 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "HCLTECH"}, headers=hdr)
    assert r2.status_code == 202
    s2 = client.get(f"{API_PREFIX}/analysis/status/{r2.json()['task_id']}", headers=hdr).json()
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
    hdr = _auth_header(1, "premium", clock=lambda: now[0])

    unknown = client.get(f"{API_PREFIX}/analysis/status/00000000-0000-4000-8000-000000000000", headers=hdr)
    assert unknown.status_code == 404
    assert unknown.json()["code"] == 404

    no_sig = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "JIOFIN"}, headers=hdr)
    assert no_sig.status_code == 404
    assert no_sig.json() == {"error": "No signal for JIOFIN", "code": 404}


def test_analysis_routes_require_premium() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    client = _build_client(fake_redis, _FakeAnalysisStore(), now)

    assert client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}).status_code == 401
    assert client.get(f"{API_PREFIX}/analysis/status/abc").status_code == 401

    free_hdr = _auth_header(3, "free", clock=lambda: now[0])
    gen = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}, headers=free_hdr)
    assert gen.status_code == 403
    assert gen.json() == {"error": "Premium subscription required", "code": 403}
    st = client.get(f"{API_PREFIX}/analysis/status/abc", headers=free_hdr)
    assert st.status_code == 403
    assert st.json() == {"error": "Premium subscription required", "code": 403}


def test_generate_hourly_cap_of_5_per_user_not_ip(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # Both users share the SAME IP; limits are isolated per user id.
    alice_client = _build_client(fake_redis, fake_store, now, client_host="10.0.1.1")
    alice_other_ip = _build_client(fake_redis, fake_store, now, client_host="10.0.9.9")
    alice_hdr = _auth_header(1, "premium", clock=lambda: now[0])
    bob_hdr = _auth_header(2, "premium", clock=lambda: now[0])

    for sym in symbols[:5]:
        resp = alice_client.post(
            f"{API_PREFIX}/analysis/generate",
            json={"symbol": sym},
            headers=alice_hdr,
        )
        assert resp.status_code == 202

    # 6th call from a DIFFERENT IP and rotating X-API-Key still hits Alice's 5/hr cap
    blocked = alice_other_ip.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers={**alice_hdr, "X-API-Key": "rotated-key"},
    )
    assert blocked.status_code == 429
    assert blocked.json()["code"] == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert any("user:1:" in k for k in fake_redis.keys("rl_analysis:*"))

    # Different user from Alice's exact IP is unaffected
    other = alice_client.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers=bob_hdr,
    )
    assert other.status_code == 202

    # Next hour window resets Alice's cap (no sleep)
    now[0] += 3600.0
    alice_hdr_next = _auth_header(1, "premium", clock=lambda: now[0])
    after_hour = alice_client.post(
        f"{API_PREFIX}/analysis/generate",
        json={"symbol": symbols[5]},
        headers=alice_hdr_next,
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
    hdr = _auth_header(1, "premium", clock=lambda: now[0])
    gen = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}, headers=hdr)
    assert gen.status_code == 202

    status_resp = client.get(f"{API_PREFIX}/analysis/status/{gen.json()['task_id']}", headers=hdr)
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["status"] == "done"
    assert body["result"] is not None
    assert body["result"]["stance"] == "HOLD"
    assert body["result"]["cited_articles"] == {"A1": "https://example.com/infy"}


def test_status_returns_tasks_own_ds_even_when_newer_ds_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    older_ds = date(2026, 12, 15)
    newer_ds = date(2026, 12, 18)

    older_df = _analysis_ok_df("INFY", older_ds)
    older_df["stance"] = "HOLD"
    older_df["created_at"] = datetime(2026, 12, 15, 11, 0, tzinfo=timezone.utc)

    newer_df = _analysis_ok_df("INFY", newer_ds)
    newer_df["stance"] = "SELL"
    newer_df["created_at"] = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)

    fake_store = _FakeAnalysisStore(
        signals_by_symbol={"INFY": _signal_df("INFY", older_ds)},
        analysis_by_symbol={"INFY": newer_df},
    )

    def _fake_analyze(symbol: str, ds: str, *, store=None, cache=None, **kwargs):
        fake_store.upsert_analysis(older_df.iloc[0].to_dict())
        return types.SimpleNamespace(status="ok", prompt_version="v1", errors=[])

    monkeypatch.setattr("src.llm.analysis_chain.analyze_symbol", _fake_analyze)

    client = _build_client(fake_redis, fake_store, now)
    hdr = _auth_header(1, "premium", clock=lambda: now[0])
    gen_resp = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}, headers=hdr)
    assert gen_resp.status_code == 202
    task_id = gen_resp.json()["task_id"]

    status_resp = client.get(f"{API_PREFIX}/analysis/status/{task_id}", headers=hdr)
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["status"] == "done"
    assert body["result"] is not None
    assert body["result"]["trade_date"] == "2026-12-15"
    assert body["result"]["stance"] == "HOLD"


def test_status_returns_matching_prompt_version_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]
    ds = date(2026, 12, 18)

    v1_df = _analysis_ok_df("INFY", ds)
    v1_df["prompt_version"] = "v1"
    v1_df["stance"] = "HOLD"
    v1_df["created_at"] = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    v2_df = _analysis_ok_df("INFY", ds)
    v2_df["prompt_version"] = "v2"
    v2_df["stance"] = "BUY"
    v2_df["created_at"] = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)

    other_day_df = _analysis_ok_df("INFY", date(2026, 12, 19))
    other_day_df["prompt_version"] = "v2"
    other_day_df["stance"] = "SELL"
    other_day_df["created_at"] = datetime(2026, 12, 19, 11, 0, tzinfo=timezone.utc)

    fake_store = _FakeAnalysisStore(
        signals_by_symbol={"INFY": _signal_df("INFY", ds)},
        analysis_by_symbol={
            "INFY": pd.concat([v1_df, v2_df, other_day_df], ignore_index=True)
        },
    )

    monkeypatch.setattr("config.settings.PROMPT_VERSION", "v1")
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            status="ok", prompt_version="v1", errors=[]
        ),
    )

    client = _build_client(fake_redis, fake_store, now)
    hdr = _auth_header(1, "premium", clock=lambda: now[0])
    gen_v1 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}, headers=hdr)
    assert gen_v1.status_code == 202
    task_v1 = gen_v1.json()["task_id"]
    assert fake_redis.hget(f"analysis_task:{task_v1}", "prompt_version") == "v1"

    body_v1 = client.get(f"{API_PREFIX}/analysis/status/{task_v1}", headers=hdr).json()
    assert body_v1["status"] == "done"
    assert body_v1["result"]["prompt_version"] == "v1"
    assert body_v1["result"]["stance"] == "HOLD"
    assert body_v1["result"]["trade_date"] == "2026-12-18"

    # Worker result can also record/update prompt_version (e.g. v2)
    monkeypatch.setattr("config.settings.PROMPT_VERSION", "v2")
    monkeypatch.setattr(
        "src.llm.analysis_chain.analyze_symbol",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            status="ok", prompt_version="v2", errors=[]
        ),
    )
    gen_v2 = client.post(f"{API_PREFIX}/analysis/generate", json={"symbol": "INFY"}, headers=hdr)
    assert gen_v2.status_code == 202
    task_v2 = gen_v2.json()["task_id"]
    body_v2 = client.get(f"{API_PREFIX}/analysis/status/{task_v2}", headers=hdr).json()
    assert body_v2["result"]["prompt_version"] == "v2"
    assert body_v2["result"]["stance"] == "BUY"

    # Legacy Redis hash lacking prompt_version falls back to exact (symbol, ds) lookup
    legacy_id = str(uuid.uuid4())
    fake_redis.hset(
        f"analysis_task:{legacy_id}",
        mapping={
            "task_id": legacy_id,
            "symbol": "INFY",
            "ds": "2026-12-18",
            "status": "done",
            "error": "",
        },
    )
    legacy_body = client.get(f"{API_PREFIX}/analysis/status/{legacy_id}", headers=hdr).json()
    assert legacy_body["status"] == "done"
    assert legacy_body["result"]["trade_date"] == "2026-12-18"
    assert legacy_body["result"]["stance"] == "BUY"


def test_status_missing_or_malformed_exact_row_does_not_fall_back_to_other_date() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    now = [1_700_000_010.0]

    newer_df = _analysis_ok_df("INFY", date(2026, 12, 18))
    failed_exact_df = pd.DataFrame(
        [
            {
                "symbol": "INFY",
                "trade_date": date(2026, 12, 15),
                "prompt_version": "v1",
                "status": "failed",
            }
        ]
    )
    malformed_exact_df = pd.DataFrame(
        [
            {
                "symbol": "INFY",
                "trade_date": date(2026, 12, 16),
                "prompt_version": "",
                "status": "ok",
                "stance": "BUY",
            }
        ]
    )
    fake_store = _FakeAnalysisStore(
        analysis_by_symbol={
            "INFY": pd.concat([newer_df, failed_exact_df, malformed_exact_df], ignore_index=True)
        }
    )
    client = _build_client(fake_redis, fake_store, now)
    hdr = _auth_header(1, "premium", clock=lambda: now[0])

    cases = [
        # Missing exact ds row in store (only 2026-12-18 exists, not 2026-12-14)
        {"symbol": "INFY", "ds": "2026-12-14", "prompt_version": "v1"},
        # Exact date exists under v1 only, not v9
        {"symbol": "INFY", "ds": "2026-12-18", "prompt_version": "v9"},
        # Task hash missing ds
        {"symbol": "INFY", "prompt_version": "v1"},
        # Task hash has malformed ds
        {"symbol": "INFY", "ds": "not-a-date", "prompt_version": "v1"},
        # Exact row is status='failed' -> analysis_df_to_summary rejects it
        {"symbol": "INFY", "ds": "2026-12-15", "prompt_version": "v1"},
        # Exact row has blank prompt_version -> analysis_df_to_summary rejects it
        {"symbol": "INFY", "ds": "2026-12-16"},
    ]

    for extra in cases:
        tid = str(uuid.uuid4())
        fake_redis.hset(
            f"analysis_task:{tid}",
            mapping={"task_id": tid, "status": "done", "error": "", **extra},
        )
        resp = client.get(f"{API_PREFIX}/analysis/status/{tid}", headers=hdr)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "done"
        assert body["result"] is None


def test_datastore_get_analysis_exact_sql_lookup() -> None:
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE stock_analysis (
                    symbol TEXT,
                    trade_date DATE,
                    prompt_version TEXT,
                    model TEXT,
                    status TEXT,
                    stance TEXT,
                    confidence_pct REAL,
                    macro_context TEXT,
                    company_developments TEXT,
                    risk_adjusted_view TEXT,
                    key_risks TEXT,
                    cited_articles TEXT,
                    disclaimer TEXT,
                    input_hash TEXT,
                    tokens_in INTEGER,
                    tokens_out INTEGER,
                    errors TEXT,
                    created_at TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO stock_analysis (
                    symbol, trade_date, prompt_version, status, stance, created_at
                ) VALUES
                    ('INFY', '2026-12-15', 'v1', 'ok', 'HOLD', '2026-12-15T10:00:00Z'),
                    ('INFY', '2026-12-18', 'v1', 'ok', 'BUY', '2026-12-18T10:00:00Z'),
                    ('INFY', '2026-12-18', 'v2', 'ok', 'SELL', '2026-12-18T11:00:00Z'),
                    ('TCS', '2026-12-18', 'v1', 'failed', NULL, '2026-12-18T12:00:00Z')
                """
            )
        )

    store = DataStore(engine=engine)
    try:
        df_old = store.get_analysis("infy.ns", "2026-12-15", prompt_version="v1")
        assert len(df_old) == 1
        assert list(df_old.columns) == list(store._ANALYSIS_COLUMNS)
        assert df_old.iloc[0]["symbol"] == "INFY"
        assert str(df_old.iloc[0]["trade_date"]) == "2026-12-15"
        assert df_old.iloc[0]["stance"] == "HOLD"

        df_v1 = store.get_analysis("INFY", date(2026, 12, 18), prompt_version="v1")
        assert len(df_v1) == 1
        assert df_v1.iloc[0]["stance"] == "BUY"

        df_v2 = store.get_analysis("INFY", date(2026, 12, 18), prompt_version="v2")
        assert len(df_v2) == 1
        assert df_v2.iloc[0]["stance"] == "SELL"

        # No prompt_version -> exact (symbol, trade_date) lookup picks newest created_at
        df_any_pv = store.get_analysis("INFY", "2026-12-18", prompt_version=None)
        assert len(df_any_pv) == 1
        assert df_any_pv.iloc[0]["prompt_version"] == "v2"

        # Status-agnostic exact lookup returns failed row so caller validates status
        df_failed = store.get_analysis("TCS", "2026-12-18", prompt_version="v1")
        assert len(df_failed) == 1
        assert df_failed.iloc[0]["status"] == "failed"

        # Missing/malformed inputs return empty DataFrame with canonical columns
        for bad_call in (
            store.get_analysis("INFY", "2026-12-16", prompt_version="v1"),
            store.get_analysis("INFY", "2026-12-18", prompt_version="v9"),
            store.get_analysis("INFY", "not-a-date", prompt_version="v1"),
            store.get_analysis("", "2026-12-18"),
            store.get_analysis("INFY' OR '1'='1", "2026-12-18"),
        ):
            assert bad_call.empty
            assert list(bad_call.columns) == list(store._ANALYSIS_COLUMNS)
    finally:
        store.close()
