"""
tests/test_nifty_narrative.py

Offline unit tests for NIFTY narrative schemas, prompt builder, validators,
and narrate_nifty chain (Step 2.4-S10). Uses FakeLLMClient only.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

import config.settings as settings
import src.llm.analysis_chain as analysis_chain
from src.llm.client import FakeLLMClient
from src.llm.nifty_chain import narrate_nifty
from src.llm.prompts import build_nifty_prompt
from src.llm.validate import validate_nifty_narrative


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> bool:
        self.data[key] = str(value)
        return True

    def incr(self, key: str) -> int:
        val = int(self.data.get(key, "0")) + 1
        self.data[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        return True


class FakeStore:
    def __init__(self, prediction_row: dict[str, Any] | None) -> None:
        self.prediction = dict(prediction_row) if prediction_row is not None else None

    def get_latest_nifty_prediction(self, trade_date: str | date | None = None) -> pd.DataFrame:
        if self.prediction is None:
            return pd.DataFrame()
        return pd.DataFrame([self.prediction])

    def upsert_nifty_prediction(self, row: dict[str, Any]) -> int:
        self.prediction = dict(row)
        return 1


@pytest.fixture(autouse=True)
def _fast_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_MIN_SECONDS_BETWEEN_CALLS", 0.0)
    monkeypatch.setattr(settings, "LLM_DAILY_MAX_CALLS", 150)
    analysis_chain._LOCAL_DAILY_CALLS.clear()
    analysis_chain._LAST_CALL_MONOTONIC = None


def _make_prediction(prob_up: float = 0.5813) -> dict[str, Any]:
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    conf = prob_up if direction == "UP" else 1.0 - prob_up
    return {
        "trade_date": "2026-12-09",
        "prob_up": prob_up,
        "prob_std": 0.0119,
        "direction": direction,
        "confidence": conf,
        "drivers": {
            "top_drivers": [
                {"feature": "spx_ret_1d", "value": 0.004782, "shap": 0.110977, "direction": "up"},
                {"feature": "fii_z_5d", "value": -1.753379, "shap": -0.050372, "direction": "down"},
                {"feature": "nifty_rsi_14", "value": 64.94394, "shap": 0.03512, "direction": "up"},
            ]
        },
        "narrative": None,
        "model_version": "v20261217_095605",
    }


def _make_index_df() -> pd.DataFrame:
    dates = [
        date(2026, 12, 2),
        date(2026, 12, 3),
        date(2026, 12, 4),
        date(2026, 12, 5),
        date(2026, 12, 8),
        date(2026, 12, 9),
    ]
    closes = [24500.0, 24520.0, 24550.0, 24580.0, 24610.0, 24650.0]
    return pd.DataFrame({"trade_date": dates, "close": closes})


def _valid_narrative(prob_up: float = 0.5813) -> dict[str, Any]:
    if abs(prob_up - 0.5) < 0.03:
        return {
            "headline": f"NIFTY 50 model leans higher with no clear edge (prob_up={prob_up:.4f})",
            "explanation": (
                f"The quantitative model outputs prob_up={prob_up:.4f} with prob_std=0.0119, "
                "indicating no clear edge after a prior close of 24610.00. "
                "Top drivers include spx_ret_1d at 0.004782 and nifty_rsi_14 at 64.94394."
            ),
            "key_drivers": [
                {"feature": "spx_ret_1d", "direction": "up"},
                {"feature": "fii_z_5d", "direction": "down"},
            ],
            "caveat": "This model output is purely probabilistic and not investment advice.",
        }
    return {
        "headline": "NIFTY 50 model points higher on overnight SPX gain",
        "explanation": (
            "The model estimates prob_up=0.5813 with ensemble prob_std=0.0119 after the prior close of 24610.00. "
            "The main upward drivers are spx_ret_1d at 0.004782 and nifty_rsi_14 at 64.94394."
        ),
        "key_drivers": [
            {"feature": "spx_ret_1d", "direction": "up"},
            {"feature": "fii_z_5d", "direction": "down"},
            {"feature": "nifty_rsi_14", "direction": "up"},
        ],
        "caveat": "This model forecast is probabilistic and carries uncertainty.",
    }


def test_valid_narrative_and_cache_hit_zero_calls() -> None:
    pred = _make_prediction(0.5813)
    store = FakeStore(pred)
    cache = FakeRedis()
    client = FakeLLMClient([_valid_narrative(0.5813)])
    idx_df = _make_index_df()

    prompt = build_nifty_prompt(pred, [("2026-12-08", 24610.0)])
    assert "0.5813" in prompt

    res1 = narrate_nifty("2026-12-09", store, client, cache, index_df=idx_df)
    assert res1["status"] == "ok", res1["errors"]
    assert res1["cached"] is False
    assert res1["tokens_in"] > 0
    assert res1["narrative"]["disclaimer"] == settings.SEBI_DISCLAIMER
    assert len(client.calls) == 1
    assert store.prediction["narrative"]["disclaimer"] == settings.SEBI_DISCLAIMER

    # Second run -> cache hit, 0 LLM calls, 0 tokens
    res2 = narrate_nifty("2026-12-09", store, client, cache, index_df=idx_df)
    assert res2["status"] == "ok"
    assert res2["cached"] is True
    assert res2["tokens_in"] == 0
    assert res2["tokens_out"] == 0
    assert len(client.calls) == 1


def test_direction_contradicting_prob_up_fails_and_keeps_null_on_retry_fail() -> None:
    pred = _make_prediction(0.46)
    bad = _valid_narrative(0.5813)
    bad["headline"] = "NIFTY will rise today"
    bad["explanation"] = "The model predicts prob_up=0.4600 with prob_std=0.0119, pointing to a rise."

    report = validate_nifty_narrative(bad, pred)
    assert not report.ok
    assert any("direction" in e.lower() for e in report.errors)

    store = FakeStore(pred)
    client = FakeLLMClient([bad, bad])
    res = narrate_nifty("2026-12-09", store, client, FakeRedis(), index_df=_make_index_df())
    assert res["status"] == "failed"
    assert res["narrative"] is None
    assert store.prediction["narrative"] is None
    assert len(client.calls) == 2


def test_ungrounded_number_fails_validation() -> None:
    pred = _make_prediction(0.5813)
    bad = _valid_narrative(0.5813)
    bad["explanation"] = (
        "The model sees higher odds at prob_up=0.5813 and expects a 3.8% rally to 25999."
    )
    report = validate_nifty_narrative(bad, pred, last_5_closes=[("2026-12-08", 24610.0)])
    assert not report.ok
    assert any("3.8" in e or "25999" in e for e in report.errors)


def test_missing_no_clear_edge_at_prob_051_fails() -> None:
    pred = _make_prediction(0.51)
    bad = _valid_narrative(0.51)
    bad["headline"] = "NIFTY 50 model leans higher"
    bad["explanation"] = "The model estimates prob_up=0.5100 with prob_std=0.0119."

    report = validate_nifty_narrative(bad, pred)
    assert not report.ok
    assert any("no clear edge" in e.lower() for e in report.errors)

    good = _valid_narrative(0.51)
    assert validate_nifty_narrative(good, pred, last_5_closes=[("2026-12-08", 24610.0)]).ok


def test_missing_probabilistic_or_banned_phrase_fails() -> None:
    pred = _make_prediction(0.5813)
    bad = _valid_narrative(0.5813)
    bad["caveat"] = "Market gains are guaranteed today."

    report = validate_nifty_narrative(bad, pred, last_5_closes=[("2026-12-08", 24610.0)])
    assert not report.ok
    assert any("probabilistic" in e.lower() for e in report.errors)
    assert any("guaranteed" in e.lower() for e in report.errors)
