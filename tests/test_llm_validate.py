"""
tests/test_llm_validate.py

Offline unit tests for src.llm.{client,prompts,schemas,validate} (Step 2.4-S6).
Uses FakeLLMClient and mocked SDK responses only — no network calls.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors as genai_errors
import pytest

import config.settings as settings
from src.llm.client import FakeLLMClient, GeminiClient, LLMClient, LLMResult, get_client
from src.llm.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from src.llm.schemas import StockAnalysis
from src.llm.validate import parse_json, validate_analysis
from src.rag.context_builder import AnalysisContext
from src.rag.retriever import Hit

_IST = timezone(timedelta(hours=5, minutes=30))


def _make_context(*, with_articles: bool = True, signal_name: str = "BUY") -> AnalysisContext:
    articles = []
    if with_articles:
        articles = [
            Hit(
                id="art1:0",
                url="https://economictimes.indiatimes.com/reliance-q3.cms",
                headline="Reliance Q3 update",
                text="Reliance Industries posted revenue growth of 12.5% and capex of Rs 15,000 Cr.",
                score=0.88,
                published_ist=datetime(2026, 12, 15, 11, 0, tzinfo=_IST),
                tickers=["RELIANCE"],
                finbert_score=0.45,
            ),
            Hit(
                id="art2:0",
                url="https://www.moneycontrol.com/news/reliance-refining.html",
                headline="Refining margins steady",
                text="Refining margins held at 8.2% despite crude volatility.",
                score=0.79,
                published_ist=datetime(2026, 12, 14, 16, 0, tzinfo=_IST),
                tickers=["RELIANCE"],
                finbert_score=0.20,
            ),
        ]

    return AnalysisContext(
        symbol="RELIANCE",
        company_name="Reliance Industries",
        sector="Energy",
        ds="2026-12-16",
        articles=articles,
        fundamentals={
            "pe_ratio": 24.52,
            "pb_ratio": 2.40,
            "roe": 0.142,
            "debt_equity": 0.45,
            "market_cap": 1850000e7,
            "updated_at": "2026-12-15",
            "point_in_time": False,
        },
        signal={
            "signal": signal_name,
            "confidence": 0.68,
            "p_sell": 0.10,
            "p_hold": 0.22,
            "p_buy": 0.68,
            "risk_score": 42.5,
            "risk_rating": "Medium",
            "explanation": "Top drivers: momentum and sentiment.",
            "model_version": "lgbm_v1",
            "trade_date": "2026-12-16",
        },
        price_pred={
            "trade_date": "2026-12-16",
            "models": [
                {
                    "model_name": "xgboost",
                    "prob_up": 0.61,
                    "pred_return": 0.0125,
                    "horizon_days": 1,
                    "model_version": "xgb_v1",
                    "trade_date": "2026-12-16",
                }
            ],
        },
        sentiment=0.35,
        missing=[] if with_articles else ["articles"],
    )


def _valid_payload(*, with_citations: bool = True) -> dict:
    cite_str = " [A1] [A2]" if with_citations else ""
    news_part = (
        f"Revenue grew 12.5% with Rs 15,000 Cr capex [A1], while refining margins held at 8.2% [A2]."
        if with_citations
        else "Recent news updates are not available."
    )
    return {
        "macro_context": (
            "Macro indicators for the Energy sector outside the supplied block are not available, "
            "while broader 3-day FinBERT sentiment stands at 0.350."
        ),
        "company_developments": (
            f"Reliance trades at P/E 24.5 and ROE 14.20% with D/E 0.45. {news_part}"
        ),
        "risk_adjusted_view": (
            f"The quant signal is BUY with confidence 0.680 and Medium risk score 42.5; "
            f"xgboost points to +1.25% return{cite_str}."
        ),
        "stance": "BUY",
        "confidence_pct": 68.0,
        "key_risks": [
            "Crude price volatility affecting refining margins.",
            "Moderate risk score of 42.5.",
        ],
        "cited_article_ids": ["A1", "A2"] if with_citations else [],
    }


def test_valid_object_with_fake_client() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    client = FakeLLMClient([payload])
    assert isinstance(client, LLMClient)

    user_prompt = build_user_prompt(ctx)
    assert "RELIANCE" in user_prompt
    assert PROMPT_VERSION == settings.PROMPT_VERSION

    res = client.complete_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        schema_name="StockAnalysis",
        json_schema=StockAnalysis.model_json_schema(),
        max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
    )
    assert res.error is None
    assert res.data is not None

    report = validate_analysis(res.data, ctx)
    assert report.ok, report.errors
    assert report.errors == []


def test_fenced_json_parsed_and_valid() -> None:
    ctx = _make_context()
    fenced = f"```json\n{json.dumps(_valid_payload(), indent=2)}\n```"
    client = FakeLLMClient([fenced])

    res = client.complete_json(SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis)
    assert res.error is None
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert report.ok, report.errors


def test_json_with_prose_around_it_takes_first_object() -> None:
    ctx = _make_context()
    first = _valid_payload()
    second = {"stance": "SELL", "extra": True}
    messy = (
        "Sure! Here is your grounded analysis:\n"
        f"{json.dumps(first)}\n"
        "Let me know if you want another summary:\n"
        f"{json.dumps(second)}"
    )
    client = FakeLLMClient([messy])
    res = client.complete_json(SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis)
    assert res.error is None
    assert res.data is not None
    assert res.data["stance"] == "BUY"
    assert validate_analysis(res.data, ctx).ok


def test_parse_json_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_json("no json here at all")
    with pytest.raises(ValueError):
        parse_json("[1, 2, 3]")


def test_missing_key_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    del payload["key_risks"]

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any("key_risks" in err for err in report.errors)


def test_wrong_stance_fails_validation() -> None:
    ctx = _make_context(signal_name="BUY")
    payload = _valid_payload()
    payload["stance"] = "SELL"

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any("stance" in err.lower() for err in report.errors)


def test_confidence_mismatch_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["confidence_pct"] = 85.0

    report = validate_analysis(payload, ctx)
    assert not report.ok
    assert any("confidence" in err.lower() for err in report.errors)


def test_ungrounded_number_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["company_developments"] = (
        "Reliance reported an EBITDA margin of 27.5% alongside P/E 24.52 and ROE 14.20%."
    )

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any("27.5" in err for err in report.errors)


def test_unknown_citation_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["cited_article_ids"] = ["A1", "A99"]

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any("A99" in err for err in report.errors)


def test_empty_articles_forbids_citations() -> None:
    ctx = _make_context(with_articles=False)
    payload = _valid_payload(with_citations=False)
    payload["company_developments"] = "No news available, though [A1] was mentioned."

    report = validate_analysis(payload, ctx)
    assert not report.ok
    assert any("citation" in err.lower() for err in report.errors)


def test_two_paragraphs_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["risk_adjusted_view"] = "   "

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any("paragraph" in err.lower() for err in report.errors)


def test_paragraph_over_120_words_fails_validation() -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["macro_context"] = " ".join(["context"] * 121)

    report = validate_analysis(payload, ctx)
    assert not report.ok
    assert any("120" in err for err in report.errors)


@pytest.mark.parametrize(
    "phrase",
    ["guaranteed", "sure-shot", "will definitely", "risk-free"],
)
def test_banned_phrase_fails_validation(phrase: str) -> None:
    ctx = _make_context()
    payload = _valid_payload()
    payload["risk_adjusted_view"] = (
        f"Quant signal is BUY with confidence 0.680 and this outcome is {phrase}."
    )

    res = FakeLLMClient([payload]).complete_json(
        SYSTEM_PROMPT, build_user_prompt(ctx), "StockAnalysis", StockAnalysis
    )
    assert res.data is not None
    report = validate_analysis(res.data, ctx)
    assert not report.ok
    assert any(phrase in err.lower() for err in report.errors)


def test_gemini_client_config_and_429_handling() -> None:
    payload = _valid_payload()
    fake_sdk = MagicMock()
    rate_err = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Rate limit exceeded. Please retry in 3.5s.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "3.5s",
                    }
                ],
            }
        },
    )
    ok_resp = SimpleNamespace(
        text=json.dumps(payload),
        usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=85),
    )
    fake_sdk.models.generate_content.side_effect = [rate_err, ok_resp]

    sleeps: list[float] = []
    client = GeminiClient(
        api_key="dummy-test-key",
        client=fake_sdk,
        sleep_fn=sleeps.append,
        max_retries=1,
    )
    res = client.complete_json("sys", "usr", "StockAnalysis", StockAnalysis, max_tokens=512)

    assert res.error is None
    assert res.data == payload
    assert res.tokens_in == 120
    assert res.tokens_out == 85
    assert sleeps == [3.5]

    called_config = fake_sdk.models.generate_content.call_args.kwargs["config"]
    assert called_config.response_mime_type == "application/json"
    assert called_config.temperature is None
    assert called_config.top_p is None
    assert called_config.top_k is None
    assert str(called_config.thinking_config.thinking_level).endswith("MINIMAL")


def test_gemini_client_daily_quota_stops_immediately() -> None:
    fake_sdk = MagicMock()
    daily_err = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel.",
                "status": "RESOURCE_EXHAUSTED",
            }
        },
    )
    fake_sdk.models.generate_content.side_effect = daily_err

    sleeps: list[float] = []
    client = GeminiClient(
        api_key="dummy-test-key",
        client=fake_sdk,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    res = client.complete_json("sys", "usr", "StockAnalysis", StockAnalysis)

    assert res == LLMResult(
        data=None,
        raw_text="",
        tokens_in=0,
        tokens_out=0,
        model=client.model,
        latency_s=res.latency_s,
        error="daily_quota",
    )
    assert sleeps == []
    assert fake_sdk.models.generate_content.call_count == 1


def test_gemini_client_missing_key_returns_error_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    client = GeminiClient()
    res = client.complete_json("sys", "usr", "StockAnalysis", StockAnalysis)
    assert res.error == "missing_api_key"
    assert res.data is None


def test_get_client_reads_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_PROVIDER", "fake")
    assert isinstance(get_client(), FakeLLMClient)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    assert isinstance(get_client(), GeminiClient)
    with pytest.raises(ValueError):
        get_client("unknown")
