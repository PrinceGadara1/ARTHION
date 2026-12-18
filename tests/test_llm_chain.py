"""
tests/test_llm_chain.py

Offline unit tests for src.llm.analysis_chain (Step 2.4-S7).
Uses FakeLLMClient, dict-backed FakeRedis, and FakeStore — no network or DB.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

import config.settings as settings
import src.llm.analysis_chain as analysis_chain
from src.llm.analysis_chain import analyze_all, analyze_symbol
from src.llm.client import FakeLLMClient, LLMResult
from src.rag.context_builder import AnalysisContext
from src.rag.retriever import Hit

_IST = timezone(timedelta(hours=5, minutes=30))


class FakeRedis:
    """Dict-backed fake Redis supporting get, set, incr, and expire."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> bool:
        self.data[key] = str(value)
        if ex is not None:
            self.ttls[key] = ex
        return True

    def incr(self, key: str) -> int:
        val = int(self.data.get(key, "0")) + 1
        self.data[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True


class BrokenRedis:
    """Simulates an unreachable Redis server."""

    def get(self, key: str) -> str | None:
        raise ConnectionError("Redis connection refused")

    def set(self, key: str, value: Any, ex: int | None = None) -> bool:
        raise ConnectionError("Redis connection refused")

    def incr(self, key: str) -> int:
        raise ConnectionError("Redis connection refused")

    def expire(self, key: str, seconds: int) -> bool:
        raise ConnectionError("Redis connection refused")


class FakeStore:
    """In-memory fake DataStore capturing upserted analysis rows and signals."""

    def __init__(self, signal_rows: list[dict[str, Any]] | None = None) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._signal_rows = signal_rows or []

    def upsert_analysis(self, row: dict[str, Any]) -> int:
        key = (str(row["symbol"]), str(row["trade_date"]), str(row["prompt_version"]))
        existing = self.rows.get(key)
        new_status = str(row.get("status", "")).strip().lower()
        if (
            existing is not None
            and str(existing.get("status", "")).strip().lower() == "ok"
            and new_status != "ok"
        ):
            return 0
        self.rows[key] = dict(row)
        return 1

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        vals = list(self.rows.values())
        if symbol:
            vals = [r for r in vals if r["symbol"] == symbol.upper()]
        return pd.DataFrame(vals)

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        vals = self._signal_rows
        if symbol:
            vals = [r for r in vals if r["symbol"] == symbol.upper()]
        return pd.DataFrame(vals)


@pytest.fixture(autouse=True)
def _fast_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_MIN_SECONDS_BETWEEN_CALLS", 0.0)
    monkeypatch.setattr(settings, "LLM_DAILY_MAX_CALLS", 150)
    analysis_chain._LOCAL_DAILY_CALLS.clear()
    analysis_chain._LAST_CALL_MONOTONIC = None


def _make_ctx(symbol: str = "RELIANCE", ds: str = "2026-12-09", article_id: str = "art1:0") -> AnalysisContext:
    return AnalysisContext(
        symbol=symbol,
        company_name=f"{symbol} Ltd",
        sector="Energy",
        ds=ds,
        articles=[
            Hit(
                id=article_id,
                url=f"https://www.moneycontrol.com/news/{article_id}.html",
                headline=f"{symbol} Q3 update",
                text=f"{symbol} reported 12.5% revenue growth in Q3.",
                score=0.9,
                published_ist=datetime(2026, 12, 9, 10, 0, tzinfo=_IST),
                tickers=[symbol],
                finbert_score=0.40,
            )
        ],
        fundamentals={"pe_ratio": 24.5, "pb_ratio": 2.3, "roe": 0.142, "debt_equity": 0.45, "updated_at": "2026-12-08"},
        signal={
            "signal": "BUY",
            "confidence": 0.68,
            "p_sell": 0.10,
            "p_hold": 0.22,
            "p_buy": 0.68,
            "risk_score": 42.5,
            "risk_rating": "Medium",
            "explanation": "Momentum positive.",
            "model_version": "lgbm_v1",
            "trade_date": ds,
        },
        price_pred=None,
        sentiment=0.35,
        missing=["price_pred"],
    )


def _valid_resp(symbol: str = "RELIANCE") -> dict[str, Any]:
    return {
        "macro_context": "Macro indicators beyond the Energy sector label are not available; 3-day FinBERT mean is 0.350.",
        "company_developments": f"{symbol} trades at P/E 24.5 and ROE 14.20% with 12.5% revenue growth [A1].",
        "risk_adjusted_view": "The quant signal is BUY with confidence 0.680 and Medium risk score 42.5.",
        "stance": "BUY",
        "confidence_pct": 68.0,
        "key_risks": ["Risk score stands at 42.5."],
        "cited_article_ids": ["A1"],
    }


def test_cache_hit_makes_zero_llm_calls() -> None:
    ctx = _make_ctx()
    cache = FakeRedis()
    store = FakeStore()
    client = FakeLLMClient([_valid_resp()])

    res1 = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res1.status == "ok"
    assert res1.cached is False
    assert res1.tokens_in > 0
    assert res1.disclaimer == settings.SEBI_DISCLAIMER
    assert res1.cited_articles == {"A1": "https://www.moneycontrol.com/news/art1:0.html"}
    assert len(client.calls) == 1
    assert f"analysis:{res1.input_hash}" in cache.data

    res2 = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res2.status == "ok"
    assert res2.cached is True
    assert res2.tokens_in == 0
    assert res2.tokens_out == 0
    assert len(client.calls) == 1


def test_changing_article_id_changes_hash_and_triggers_call() -> None:
    ctx1 = _make_ctx(article_id="art1:0")
    ctx2 = _make_ctx(article_id="art2:0")
    cache = FakeRedis()
    store = FakeStore()
    client = FakeLLMClient([_valid_resp(), _valid_resp()])

    res1 = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx1,
    )
    res2 = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx2,
    )
    assert res1.input_hash != res2.input_hash
    assert res2.cached is False
    assert len(client.calls) == 2


def test_retry_succeeds_on_second_attempt_with_error_feedback() -> None:
    ctx = _make_ctx()
    cache = FakeRedis()
    store = FakeStore()

    bad = _valid_resp()
    bad["company_developments"] = "Margin hit 27.5% last quarter [A1]."
    good = _valid_resp()

    client = FakeLLMClient([bad, good])
    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "ok"
    assert len(client.calls) == 2
    assert "27.5" in client.calls[1]["user"]
    assert f"analysis:{res.input_hash}" in cache.data


def test_two_failures_marks_failed_with_no_text_stored() -> None:
    ctx = _make_ctx()
    cache = FakeRedis()
    store = FakeStore()

    bad1 = _valid_resp()
    bad1["stance"] = "SELL"
    bad2 = _valid_resp()
    bad2["company_developments"] = "Revenue jumped 99.9% [A1]."

    client = FakeLLMClient([bad1, bad2])
    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "failed"
    assert res.macro_context is None
    assert res.company_developments is None
    assert res.risk_adjusted_view is None
    assert any("99.9" in e for e in res.errors)
    assert f"analysis:{res.input_hash}" not in cache.data

    saved = store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)]
    assert saved["status"] == "failed"
    assert saved["macro_context"] is None
    assert saved["disclaimer"] == settings.SEBI_DISCLAIMER


def test_budget_cap_skips_over_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_DAILY_MAX_CALLS", 1)
    cache = FakeRedis()
    store = FakeStore(
        signal_rows=[
            {"symbol": "INFY", "trade_date": "2026-12-09"},
            {"symbol": "RELIANCE", "trade_date": "2026-12-09"},
        ]
    )
    client = FakeLLMClient([_valid_resp("INFY"), _valid_resp("RELIANCE")])

    summary = analyze_all(
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: _make_ctx(symbol=sym, ds=ds),
    )
    assert summary["ok"] == 1
    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    assert len(client.calls) == 1
    assert store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)]["status"] == "skipped"


def test_redis_down_still_works() -> None:
    ctx = _make_ctx()
    store = FakeStore()
    client = FakeLLMClient([_valid_resp()])

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=BrokenRedis(),
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "ok"
    assert res.cached is False
    assert ("RELIANCE", "2026-12-09", settings.PROMPT_VERSION) in store.rows


def test_daily_quota_error_skips_rest_of_run() -> None:
    class QuotaClient:
        model = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.call_count = 0

        def complete_json(self, *args: Any, **kwargs: Any) -> LLMResult:
            self.call_count += 1
            return LLMResult(model=self.model, error="daily_quota")

    cache = FakeRedis()
    store = FakeStore(
        signal_rows=[
            {"symbol": "INFY", "trade_date": "2026-12-09"},
            {"symbol": "RELIANCE", "trade_date": "2026-12-09"},
            {"symbol": "TCS", "trade_date": "2026-12-09"},
        ]
    )
    client = QuotaClient()

    summary = analyze_all(
        "2026-12-09",
        store=store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: _make_ctx(symbol=sym, ds=ds),
    )
    assert client.call_count == 1
    assert summary["skipped"] == 3
    assert summary["ok"] == 0
    for sym in ("INFY", "RELIANCE", "TCS"):
        row = store.rows[(sym, "2026-12-09", settings.PROMPT_VERSION)]
        assert row["status"] == "skipped"
        assert row["errors"] == ["daily_quota"]


def test_pipeline_safe_never_raises_on_unexpected_exception() -> None:
    def boom(*args: Any, **kwargs: Any) -> AnalysisContext:
        raise RuntimeError("chroma crashed")

    store = FakeStore()
    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=FakeLLMClient(),
        cache=FakeRedis(),
        context_builder=boom,
    )
    assert res.status == "failed"
    assert any("chroma crashed" in e for e in res.errors)


def _seed_ok_row(store: FakeStore, symbol: str = "RELIANCE", ds: str = "2026-12-09") -> dict[str, Any]:
    row = {
        "symbol": symbol,
        "trade_date": ds,
        "prompt_version": settings.PROMPT_VERSION,
        "model": "gemini-3.5-flash-lite",
        "status": "ok",
        "stance": "BUY",
        "confidence_pct": 68.0,
        "macro_context": "Original macro context.",
        "company_developments": "Original company developments [A1].",
        "risk_adjusted_view": "Original risk view.",
        "key_risks": ["Original risk"],
        "cited_articles": {"A1": "https://www.moneycontrol.com/news/art1:0.html"},
        "disclaimer": settings.SEBI_DISCLAIMER,
        "input_hash": "orig_hash",
        "tokens_in": 120,
        "tokens_out": 45,
        "errors": [],
    }
    store.upsert_analysis(row)
    return row


def test_existing_ok_row_preserved_on_validation_failure() -> None:
    ctx = _make_ctx()
    store = FakeStore()
    orig = _seed_ok_row(store)

    bad = _valid_resp()
    bad["stance"] = "SELL"
    client = FakeLLMClient([bad, bad])

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=client,
        cache=FakeRedis(),
        force=True,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "failed"
    saved = store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)]
    assert saved == orig


def test_existing_ok_row_preserved_on_daily_call_cap_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_DAILY_MAX_CALLS", 0)
    ctx = _make_ctx()
    store = FakeStore()
    orig = _seed_ok_row(store)

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=FakeLLMClient([_valid_resp()]),
        cache=FakeRedis(),
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "skipped"
    assert "daily_call_cap_reached" in res.errors
    assert store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)] == orig


def test_existing_ok_row_preserved_on_daily_quota_skip() -> None:
    class QuotaClient:
        model = "gemini-3.5-flash-lite"

        def complete_json(self, *args: Any, **kwargs: Any) -> LLMResult:
            return LLMResult(model=self.model, error="daily_quota")

    store = FakeStore(
        signal_rows=[
            {"symbol": "INFY", "trade_date": "2026-12-09"},
            {"symbol": "RELIANCE", "trade_date": "2026-12-09"},
        ]
    )
    orig_infy = _seed_ok_row(store, symbol="INFY")
    orig_rel = _seed_ok_row(store, symbol="RELIANCE")

    summary = analyze_all(
        "2026-12-09",
        store=store,
        client=QuotaClient(),
        cache=FakeRedis(),
        context_builder=lambda sym, ds, store=None: _make_ctx(symbol=sym, ds=ds),
    )
    assert summary["skipped"] == 2
    assert store.rows[("INFY", "2026-12-09", settings.PROMPT_VERSION)] == orig_infy
    assert store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)] == orig_rel


def test_existing_ok_row_preserved_on_missing_api_key() -> None:
    class MissingKeyClient:
        model = "gemini-3.5-flash-lite"

        def complete_json(self, *args: Any, **kwargs: Any) -> LLMResult:
            return LLMResult(model=self.model, error="missing_api_key")

    ctx = _make_ctx()
    store = FakeStore()
    orig = _seed_ok_row(store)

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=MissingKeyClient(),
        cache=FakeRedis(),
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "failed"
    assert res.errors == ["missing_api_key"]
    assert store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)] == orig


def test_existing_ok_row_preserved_on_unexpected_exception() -> None:
    def boom(*args: Any, **kwargs: Any) -> AnalysisContext:
        raise RuntimeError("chroma crashed")

    store = FakeStore()
    orig = _seed_ok_row(store)

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=store,
        client=FakeLLMClient(),
        cache=FakeRedis(),
        context_builder=boom,
    )
    assert res.status == "failed"
    assert store.rows[("RELIANCE", "2026-12-09", settings.PROMPT_VERSION)] == orig


def test_analyze_all_cached_ok_heals_failed_and_missing_db_rows() -> None:
    cache = FakeRedis()
    seed_store = FakeStore()
    client = FakeLLMClient([_valid_resp("INFY"), _valid_resp("RELIANCE")])

    # Populate Redis cache with valid ok results via an initial store
    for sym in ("INFY", "RELIANCE"):
        ctx = _make_ctx(symbol=sym, ds="2026-12-09")
        initial = analyze_symbol(
            sym,
            "2026-12-09",
            store=seed_store,
            client=client,
            cache=cache,
            context_builder=lambda s, ds, store=None: _make_ctx(symbol=s, ds=ds),
        )
        assert initial.status == "ok"
    assert len(client.calls) == 2

    # Second store has INFY failed and RELIANCE missing
    stale_store = FakeStore(
        signal_rows=[
            {"symbol": "INFY", "trade_date": "2026-12-09"},
            {"symbol": "RELIANCE", "trade_date": "2026-12-09"},
        ]
    )
    stale_store.upsert_analysis(
        {
            "symbol": "INFY",
            "trade_date": "2026-12-09",
            "prompt_version": settings.PROMPT_VERSION,
            "status": "failed",
            "errors": ["prior_timeout"],
        }
    )

    summary = analyze_all(
        "2026-12-09",
        store=stale_store,
        client=client,
        cache=cache,
        context_builder=lambda s, ds, store=None: _make_ctx(symbol=s, ds=ds),
    )
    assert summary == {
        "ok": 2,
        "failed": 0,
        "skipped": 0,
        "cached": 2,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    assert len(client.calls) == 2  # no extra LLM calls on cache hits

    for sym in ("INFY", "RELIANCE"):
        healed = stale_store.rows[(sym, "2026-12-09", settings.PROMPT_VERSION)]
        assert healed["status"] == "ok"
        assert healed["stance"] == "BUY"
        assert healed["tokens_in"] == 0
        assert healed["tokens_out"] == 0
        assert healed["cited_articles"] == {"A1": "https://www.moneycontrol.com/news/art1:0.html"}


def test_cache_hit_db_write_failure_marks_failed_with_error() -> None:
    ctx = _make_ctx()
    cache = FakeRedis()
    good_store = FakeStore()
    client = FakeLLMClient([_valid_resp()])

    first = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=good_store,
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert first.status == "ok"

    class FailingStore:
        def upsert_analysis(self, row: dict[str, Any]) -> int:
            raise RuntimeError("pg down")

    res = analyze_symbol(
        "RELIANCE",
        "2026-12-09",
        store=FailingStore(),
        client=client,
        cache=cache,
        context_builder=lambda sym, ds, store=None: ctx,
    )
    assert res.status == "failed"
    assert res.cached is True
    assert any("db_upsert_error: RuntimeError: pg down" in e for e in res.errors)
