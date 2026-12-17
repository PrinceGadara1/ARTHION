"""
tests/test_rag_context.py

Unit tests for src/rag/context_builder.py using fake store and fake retriever
— no network, no database, no model load, no API key.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from src.rag.context_builder import (
    build_context,
    input_hash,
    numbers_in_context,
    to_prompt_block,
)
from src.rag.retriever import Hit

_IST = timezone(timedelta(hours=5, minutes=30))


class FakeStore:
    def __init__(
        self,
        *,
        fundamentals: dict | None = None,
        signals_df: pd.DataFrame | None = None,
        preds_df: pd.DataFrame | None = None,
        sentiment_df: pd.DataFrame | None = None,
    ) -> None:
        self._fundamentals = fundamentals
        self._signals_df = signals_df if signals_df is not None else pd.DataFrame()
        self._preds_df = preds_df if preds_df is not None else pd.DataFrame()
        self._sentiment_df = sentiment_df if sentiment_df is not None else pd.DataFrame()

    def get_fundamentals(self, symbol: str) -> dict | None:
        return self._fundamentals

    def get_latest_signals(self, symbol: str) -> pd.DataFrame:
        return self._signals_df

    def get_latest_predictions(self, symbol: str | None = None) -> pd.DataFrame:
        return self._preds_df

    def get_daily_sentiment(self, symbol: str, start=None, end=None) -> pd.DataFrame:
        return self._sentiment_df


def _make_hits() -> list[Hit]:
    return [
        Hit(
            id="h1:0",
            url="https://economictimes.indiatimes.com/a1",
            headline="Reliance cash flow rises",
            text="Reliance cash flow rises. Free cash flow could reach Rs 90,000 crore.",
            score=0.88,
            published_ist=datetime(2026, 12, 8, 11, 0, tzinfo=_IST),
            tickers=["RELIANCE"],
            finbert_score=0.65,
        ),
        Hit(
            id="h2:0",
            url="https://www.moneycontrol.com/a2",
            headline="Refining margin pressure",
            text="Refining margin pressure. Diesel cracks eased by 12% in Q3.",
            score=0.52,
            published_ist=datetime(2026, 12, 7, 10, 0, tzinfo=_IST),
            tickers=["RELIANCE"],
            finbert_score=-0.42,
        ),
    ]


def _full_store(signal_date: date = date(2026, 12, 9)) -> FakeStore:
    return FakeStore(
        fundamentals={
            "symbol": "RELIANCE",
            "pe_ratio": 25.4,
            "pb_ratio": 2.1,
            "roe": 0.145,
            "debt_equity": 0.38,
            "market_cap": 18_500_000_000_000.0,
            "updated_at": date(2026, 11, 8),
        },
        signals_df=pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "trade_date": signal_date,
                    "horizon_days": 5,
                    "signal": "BUY",
                    "confidence": 0.612,
                    "p_sell": 0.120,
                    "p_hold": 0.268,
                    "p_buy": 0.612,
                    "risk_score": 41.5,
                    "risk_rating": "Medium",
                    "explanation": "Momentum rose 4.2% over 20d.",
                    "model_version": "2026-12-09_s42",
                }
            ]
        ),
        preds_df=pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "trade_date": signal_date,
                    "model_name": "xgboost",
                    "horizon_days": 1,
                    "prob_up": 0.58,
                    "pred_return": 0.011,
                    "model_version": "xgb_v1",
                }
            ]
        ),
        sentiment_df=pd.DataFrame(
            [
                {"symbol": "RELIANCE", "trade_date": date(2026, 12, 9), "finbert_score": 0.30},
                {"symbol": "RELIANCE", "trade_date": date(2026, 12, 8), "finbert_score": 0.10},
            ]
        ),
    )


def test_full_context_and_numbers_in_context():
    hits = _make_hits()
    ctx = build_context(
        "RELIANCE",
        "2026-12-09",
        store=_full_store(),
        retriever=lambda *a, **kw: hits,
    )
    assert ctx.symbol == "RELIANCE"
    assert ctx.company_name == "Reliance Industries"
    assert ctx.sector == "Energy"
    assert ctx.fundamentals is not None and ctx.fundamentals["point_in_time"] is False
    assert ctx.signal is not None and ctx.signal["signal"] == "BUY"
    assert ctx.price_pred is not None
    assert ctx.sentiment == pytest.approx(0.20)
    assert ctx.missing == []

    block = to_prompt_block(ctx)
    assert "point_in_time=False" in block
    assert "[A1] 2026-12-08 (ET Markets, sentiment +0.65):" in block
    assert "[A2] 2026-12-07 (Moneycontrol, sentiment -0.42):" in block

    nums = numbers_in_context(ctx)
    assert 25.4 in nums
    assert 41.5 in nums
    assert 90000.0 in nums
    assert -0.42 in nums
    assert -12.0 not in nums  # date separator must not leak as negative number


def test_missing_signal_shows_not_available_and_records_missing():
    store = _full_store()
    store._signals_df = pd.DataFrame()
    ctx = build_context(
        "RELIANCE",
        "2026-12-09",
        store=store,
        retriever=lambda *a, **kw: _make_hits(),
    )
    assert ctx.signal is None
    assert "signal" in ctx.missing
    block = to_prompt_block(ctx)
    assert "Signal: not available" in block


def test_stale_signal_treated_as_missing_while_3_trading_days_is_kept():
    # 2026-12-04 (Fri) -> 2026-12-09 (Wed) = 3 trading days -> fresh
    ctx_fresh = build_context(
        "RELIANCE",
        "2026-12-09",
        store=_full_store(signal_date=date(2026, 12, 4)),
        retriever=lambda *a, **kw: [],
    )
    assert ctx_fresh.signal is not None
    assert "signal" not in ctx_fresh.missing

    # 2026-12-03 (Thu) -> 2026-12-09 (Wed) = 4 trading days -> stale
    ctx_stale = build_context(
        "RELIANCE",
        "2026-12-09",
        store=_full_store(signal_date=date(2026, 12, 3)),
        retriever=lambda *a, **kw: [],
    )
    assert ctx_stale.signal is None
    assert "signal" in ctx_stale.missing
    block = to_prompt_block(ctx_stale)
    assert "Signal: not available" in block
    assert "No recent news available" in block


def test_budget_trimming_drops_lowest_scoring_articles_first():
    hits = [
        Hit(
            id="high:0",
            url="https://economictimes.indiatimes.com/high",
            headline="High score story",
            text="High score story. Key contract expansion.",
            score=0.92,
            published_ist=datetime(2026, 12, 9, 10, 0, tzinfo=_IST),
            tickers=["RELIANCE"],
            finbert_score=0.40,
        ),
        Hit(
            id="low:0",
            url="https://www.moneycontrol.com/low",
            headline="Low score story",
            text="Low score story. Minor routine filing details that take extra characters.",
            score=0.31,
            published_ist=datetime(2026, 12, 8, 10, 0, tzinfo=_IST),
            tickers=["RELIANCE"],
            finbert_score=0.05,
        ),
    ]
    ctx = build_context(
        "RELIANCE",
        "2026-12-09",
        store=_full_store(),
        retriever=lambda *a, **kw: hits,
    )
    full_len = len(to_prompt_block(ctx, max_chars=5000))
    # Budget allows [A1] but forces [A2] (lowest score) to be dropped
    budget = full_len - 30
    trimmed = to_prompt_block(ctx, max_chars=budget)
    assert len(trimmed) <= budget
    assert "[A1]" in trimmed
    assert "[A2]" not in trimmed


def test_input_hash_stability_and_sensitivity():
    hits = _make_hits()
    ctx1 = build_context("RELIANCE", "2026-12-09", store=_full_store(), retriever=lambda *a, **kw: hits)
    ctx2 = build_context("RELIANCE", "2026-12-09", store=_full_store(), retriever=lambda *a, **kw: hits)
    assert input_hash(ctx1, "v1") == input_hash(ctx2, "v1")
    assert input_hash(ctx1, "v1") != input_hash(ctx1, "v2")

    modified_hits = [hits[0], Hit(**{**hits[1].__dict__, "id": "h2_changed:0"})]
    ctx3 = build_context(
        "RELIANCE",
        "2026-12-09",
        store=_full_store(),
        retriever=lambda *a, **kw: modified_hits,
    )
    assert input_hash(ctx1, "v1") != input_hash(ctx3, "v1")
