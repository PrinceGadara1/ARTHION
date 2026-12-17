"""
src/llm/prompts.py

System prompt and user-prompt builder for grounded stock analysis (Step 2.4-S6).
"""

from __future__ import annotations

from typing import Any

from config.settings import LLM_CONTEXT_MAX_CHARS, PROMPT_VERSION as SETTINGS_PROMPT_VERSION
from src.rag.context_builder import AnalysisContext, to_prompt_block

PROMPT_VERSION: str = SETTINGS_PROMPT_VERSION

SYSTEM_PROMPT: str = """You are a cautious equity-research assistant for Indian retail investors (NSE/BSE).

Strict grounding and compliance rules:
1. Use ONLY the facts, dates, ratings, and numbers present in the supplied context block. Never invent, extrapolate, or recall external facts or numbers.
2. If any requested detail is missing or not in the context, write "not available".
3. Do NOT provide price targets, personalized investment advice, or buy/sell timing guarantees.
4. Never use certainty or promotional phrases such as "guaranteed", "sure-shot", "will definitely", or "risk-free".
5. Output ONLY a single valid JSON object matching the required schema — no markdown, no extra prose.
6. "stance" MUST repeat the quant signal in the context exactly ("BUY", "HOLD", or "SELL"; use "HOLD" only if the signal is not available).
7. "confidence_pct" MUST repeat the quant signal confidence in percentage form (100 * confidence, e.g. 0.650 -> 65.0; 0.0 if not available).
8. Write three distinct non-empty single paragraphs, each at most 120 words:
   - "macro_context": macro and sector backdrop grounded in the context (write "not available" if none is supplied).
   - "company_developments": company-specific fundamentals, sentiment, price predictions, and cited news developments from the context.
   - "risk_adjusted_view": risk-adjusted view explaining the quant signal, confidence, and risk rating without altering the signal.
9. When referencing numbers in the three paragraphs, reproduce numbers from the context accurately without inventing new percentages, decimals, or rupee amounts. Keep all dates in YYYY-MM-DD format (e.g. 2026-11-08) rather than spelling out month names.
10. Cite supporting news items inline as [A1], [A2], etc., and list those IDs (e.g. ["A1"]) in "cited_article_ids". If no news articles are supplied, leave "cited_article_ids" empty and do not cite any article in the text.
11. "key_risks" may contain at most 3 concise risk items grounded in the context.
"""


def build_user_prompt(
    ctx: AnalysisContext,
    max_chars: int = LLM_CONTEXT_MAX_CHARS,
) -> str:
    """Build the user prompt by combining the grounded context block and task instructions."""
    context_block = to_prompt_block(ctx, max_chars=max_chars)

    if ctx.signal:
        sig = ctx.signal.get("signal", "HOLD")
        conf = ctx.signal.get("confidence")
        conf_note = f"{float(conf) * 100:.1f}" if conf is not None else "0.0"
        signal_instruction = (
            f"Set stance={sig!r} and confidence_pct={conf_note} to match the quant signal."
        )
    else:
        signal_instruction = "Quant signal is not available; set stance='HOLD' and confidence_pct=0.0."

    if ctx.articles:
        valid_ids = ", ".join(cid for cid, _ in ctx.cited_articles())
        citation_instruction = f"Only cite article IDs from [{valid_ids}]."
    else:
        citation_instruction = "No news articles are supplied; leave cited_article_ids=[] and cite no articles."

    instruction = (
        f"Analyze {ctx.symbol} ({ctx.company_name}) as of {ctx.ds} using ONLY the context above.\n"
        f"{signal_instruction}\n"
        f"{citation_instruction}\n"
        "Keep each of macro_context, company_developments, and risk_adjusted_view to one paragraph of <= 120 words.\n"
        "Return ONLY JSON matching the StockAnalysis schema."
    )
    return f"{context_block}\n\n{instruction}"


NIFTY_SYSTEM_PROMPT: str = """You are a cautious market-model explainer for Indian retail investors.

Strict rules:
1. Explain ONLY what the quantitative NIFTY 50 model output shows. Never add a personal market view, macro forecast, or price target of your own.
2. Use ONLY the numbers explicitly supplied in the prompt (prob_up, prob_std, confidence, top drivers with values, and last 5 NIFTY closes). Never invent or extrapolate numbers.
3. Return ONLY a single valid JSON object matching the NiftyNarrative schema:
   - "headline": concise one-line summary matching the model direction.
   - "explanation": 2 to 3 clear sentences summarizing the model probability, uncertainty (prob_std), recent closes, and top drivers.
   - "key_drivers": list of up to 3 objects {"feature": str, "direction": "up" | "down"} from the supplied top drivers.
   - "caveat": explicit disclaimer stating that the prediction is probabilistic and uncertain (must contain the word "probabilistic").
4. Direction wording in "headline" and "explanation" MUST match prob_up:
   - If prob_up > 0.5: use upward wording ("up", "higher", "gain") and do NOT use downward words ("down", "lower", "decline", "fall") in headline or explanation (describe offsetting drivers as "headwind" or "negative contribution" instead).
   - If prob_up < 0.5: use downward wording ("down", "lower", "decline") and do NOT use upward words ("up", "higher", "gain", "rise") in headline or explanation (describe offsetting drivers as "tailwind" or "positive contribution" instead).
5. If |prob_up - 0.5| < 0.03, you MUST include the exact phrase "no clear edge" in the headline or explanation.
6. Never use banned certainty words ("guaranteed", "sure-shot", "will definitely", "risk-free").
"""


def _extract_top_drivers(drivers_obj: Any) -> list[dict[str, Any]]:
    if isinstance(drivers_obj, dict):
        raw = drivers_obj.get("top_drivers", [])
        return list(raw) if isinstance(raw, list) else []
    if isinstance(drivers_obj, list):
        return list(drivers_obj)
    return []


def build_nifty_prompt(
    prediction: dict[str, Any],
    last_5_closes: list[tuple[Any, float]] | None = None,
) -> str:
    """Build the user prompt for NiftyNarrative from a `nifty_predictions` row."""
    prob_up = float(prediction["prob_up"])
    prob_std = float(prediction["prob_std"])
    confidence = float(prediction["confidence"])
    direction = str(prediction["direction"]).strip().upper()
    trade_date = str(prediction["trade_date"])
    model_version = str(prediction.get("model_version") or "unknown")

    top_drivers = _extract_top_drivers(prediction.get("drivers"))
    if top_drivers:
        driver_lines = [
            f"  - {d['feature']}: value={d.get('value')}, shap={d.get('shap')}, direction={d.get('direction')}"
            for d in top_drivers[:3]
        ]
    else:
        driver_lines = ["  - not available"]

    closes_src = last_5_closes if last_5_closes is not None else prediction.get("last_5_closes")
    if closes_src:
        close_lines = [f"  - {d}: {float(c):.2f}" for d, c in closes_src]
    else:
        close_lines = ["  - not available"]

    no_edge_note = (
        "Edge Note: |prob_up - 0.5| < 0.03 — you MUST include the exact phrase 'no clear edge'."
        if abs(prob_up - 0.5) < 0.03
        else f"Direction alignment: prob_up={prob_up:.4f} ({direction})."
    )

    return (
        f"NIFTY 50 Next-Day Model Output for {trade_date} (model {model_version}):\n"
        f"- Direction: {direction}\n"
        f"- prob_up: {prob_up:.4f}\n"
        f"- prob_std: {prob_std:.4f}\n"
        f"- confidence: {confidence:.4f}\n"
        f"Top Drivers:\n" + "\n".join(driver_lines) + "\n"
        f"Last 5 NIFTY Closes (<= T-1):\n" + "\n".join(close_lines) + "\n\n"
        f"{no_edge_note}\n"
        "Explain this model output in 2-3 sentences using ONLY the supplied numbers. "
        "Include 'probabilistic' in caveat. Return ONLY JSON matching NiftyNarrative."
    )
