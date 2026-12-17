"""
src/llm/validate.py

JSON extraction and strict grounding/schema/compliance validators for
LLM-generated StockAnalysis payloads (Step 2.4-S6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import re
from typing import Any

from pydantic import ValidationError

from config.settings import LLM_CONTEXT_MAX_CHARS
from src.llm.schemas import NiftyNarrative, StockAnalysis
from src.rag.context_builder import AnalysisContext, numbers_in_context

BANNED_PHRASES: tuple[str, ...] = (
    "guaranteed",
    "sure-shot",
    "will definitely",
    "risk-free",
)

MAX_PARAGRAPH_WORDS = 120

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_DATE_TOKEN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CITATION_TAG_RE = re.compile(r"\[A\d+\]")
_INLINE_CITATION_ID_RE = re.compile(r"\[(A\d+)\]")
_BRACKETED_ID_RE = re.compile(r"^\[(A\d+)\]$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{2,3})*(?:\.\d+)?")
_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE))
    for phrase in BANNED_PHRASES
)
_NIFTY_50_RE = re.compile(r"\bNIFTY\s+50\b", re.IGNORECASE)
_UP_WORD_RE = re.compile(
    r"\b(up|higher|gain|gains|rise|rises|rising|bullish|upward|upwards|rally|advance|advances)\b",
    re.IGNORECASE,
)
_DOWN_WORD_RE = re.compile(
    r"\b(down|lower|decline|declines|declining|fall|falls|falling|drop|drops|bearish|downward|downwards|loss|losses|slide)\b",
    re.IGNORECASE,
)


@dataclass
class ValidationReport:
    """Result of validating an LLM stock-analysis payload against context."""

    ok: bool
    errors: list[str] = field(default_factory=list)


def _decode_first_object(candidate: str) -> dict[str, Any] | None:
    """Scan `candidate` for the first top-level JSON object and decode it."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = candidate.find("{", idx)
        if start == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(candidate, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            return obj
        idx = start + 1


def parse_json(text: str) -> dict[str, Any]:
    """
    Extract and parse the first top-level JSON object from `text`.

    Strips markdown code fences and surrounding prose before decoding.
    Raises ValueError if no valid JSON object is found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response text")

    for match in _FENCE_RE.finditer(text):
        fenced_obj = _decode_first_object(match.group(1))
        if fenced_obj is not None:
            return fenced_obj

    obj = _decode_first_object(text)
    if obj is not None:
        return obj

    raise ValueError("No valid top-level JSON object found in text")


def _get_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_numbers(text: str) -> list[tuple[str, float]]:
    """Extract numeric tokens (percentages, decimals, rupee figures) from prose."""
    scrubbed = _DATE_TOKEN_RE.sub(" ", text)
    scrubbed = _CITATION_TAG_RE.sub(" ", scrubbed)
    results: list[tuple[str, float]] = []
    for raw in _NUMBER_RE.findall(scrubbed):
        cleaned = raw.replace(",", "")
        try:
            val = float(cleaned)
        except ValueError:
            continue
        results.append((raw, val))
    return results


def _decimal_places(raw_token: str) -> int:
    cleaned = raw_token.replace(",", "")
    if "." not in cleaned:
        return 0
    return len(cleaned.split(".", 1)[1])


def _is_number_grounded(val: float, raw_tok: str, ctx_nums: set[float]) -> bool:
    """Return True if `val` matches any context number within 0.5% relative or rounding."""
    if not ctx_nums:
        return False

    decimals = _decimal_places(raw_tok)
    quant = Decimal(10) ** -decimals
    try:
        val_dec = Decimal(raw_tok.replace(",", ""))
    except InvalidOperation:
        val_dec = None

    for ctx_val in ctx_nums:
        if ctx_val == 0.0:
            if val == 0.0:
                return True
        elif abs(val - ctx_val) <= 0.005 * abs(ctx_val):
            return True

        if round(ctx_val, decimals) == round(val, decimals):
            return True

        if val_dec is not None:
            try:
                rounded_half_up = Decimal(str(ctx_val)).quantize(
                    quant, rounding=ROUND_HALF_UP
                )
                if rounded_half_up == val_dec:
                    return True
            except InvalidOperation:
                pass

    return False


def _normalize_citation_id(cid: str) -> str:
    stripped = cid.strip()
    match = _BRACKETED_ID_RE.match(stripped)
    return match.group(1) if match else stripped


def validate_analysis(
    obj: dict[str, Any] | StockAnalysis,
    ctx: AnalysisContext,
    max_chars: int = LLM_CONTEXT_MAX_CHARS,
) -> ValidationReport:
    """
    Validate schema, paragraph constraints, signal fidelity, citations,
    numeric grounding, and banned phrases for an LLM StockAnalysis output.
    """
    errors: list[str] = []

    if isinstance(obj, StockAnalysis):
        model = obj
    else:
        try:
            model = StockAnalysis.model_validate(obj)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
                errors.append(f"schema_error: {loc}: {err.get('msg', 'invalid')}")
            return ValidationReport(ok=False, errors=errors)

    paragraph_fields = (
        ("macro_context", model.macro_context),
        ("company_developments", model.company_developments),
        ("risk_adjusted_view", model.risk_adjusted_view),
    )
    non_empty_paragraphs: list[str] = []
    for name, raw_text in paragraph_fields:
        stripped = raw_text.strip()
        if not stripped:
            errors.append(f"paragraph_empty: {name} must be non-empty")
            continue
        sub_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(stripped) if p.strip()]
        if len(sub_paras) != 1:
            errors.append(
                f"paragraph_count: {name} must be a single paragraph (got {len(sub_paras)})"
            )
        non_empty_paragraphs.extend(sub_paras)
        word_count = len(stripped.split())
        if word_count > MAX_PARAGRAPH_WORDS:
            errors.append(
                f"paragraph_too_long: {name} has {word_count} words (max {MAX_PARAGRAPH_WORDS})"
            )

    if len(non_empty_paragraphs) != 3 and not any(
        e.startswith(("paragraph_empty:", "paragraph_count:")) for e in errors
    ):
        errors.append(
            f"paragraph_count: expected exactly 3 paragraphs, got {len(non_empty_paragraphs)}"
        )

    if ctx.signal is not None:
        expected_signal = _get_field(ctx.signal, "signal")
        if expected_signal is not None:
            expected_stance = str(expected_signal).strip().upper()
            if model.stance != expected_stance:
                errors.append(
                    f"stance_mismatch: got {model.stance!r}, expected {expected_stance!r}"
                )

        expected_conf = _get_field(ctx.signal, "confidence")
        if expected_conf is not None:
            expected_pct = 100.0 * float(expected_conf)
            if abs(model.confidence_pct - expected_pct) > 1.0:
                errors.append(
                    f"confidence_mismatch: got {model.confidence_pct:.2f}, "
                    f"expected {expected_pct:.2f} (tolerance 1.0)"
                )

    valid_ids = {cid for cid, _ in ctx.cited_articles()}
    combined_paragraphs = "\n".join(text for _, text in paragraph_fields)
    inline_cites = _INLINE_CITATION_ID_RE.findall(combined_paragraphs)

    if not ctx.articles:
        if model.cited_article_ids:
            errors.append(
                f"citation_when_no_articles: cited_article_ids must be empty, got {model.cited_article_ids}"
            )
        if inline_cites:
            errors.append(
                f"citation_when_no_articles: text must not cite articles when context has none (found {inline_cites})"
            )
    else:
        for cid in model.cited_article_ids:
            norm = _normalize_citation_id(cid)
            if norm not in valid_ids:
                errors.append(f"unknown_citation: {cid!r} is not in context articles")
        for inline_id in inline_cites:
            if inline_id not in valid_ids:
                errors.append(
                    f"unknown_citation: inline [{inline_id}] is not in context articles"
                )

    ctx_nums = numbers_in_context(ctx, max_chars=max_chars)
    if ctx.signal is not None:
        sig_conf = _get_field(ctx.signal, "confidence")
        if sig_conf is not None:
            ctx_nums.add(round(100.0 * float(sig_conf), 1))
    for field_name, para_text in paragraph_fields:
        for raw_tok, val in _extract_numbers(para_text):
            if not _is_number_grounded(val, raw_tok, ctx_nums):
                errors.append(
                    f"ungrounded_number: {raw_tok} in {field_name} is not grounded in context"
                )

    all_prose = "\n".join([combined_paragraphs, *model.key_risks])
    for phrase, pattern in _BANNED_PATTERNS:
        if pattern.search(all_prose):
            errors.append(f"banned_phrase: contains forbidden phrase {phrase!r}")

    return ValidationReport(ok=len(errors) == 0, errors=errors)


def _numbers_in_nifty_prediction(
    prediction: dict[str, Any],
    last_5_closes: list[tuple[Any, float]] | None = None,
) -> set[float]:
    nums: set[float] = set()
    for key in ("prob_up", "prob_std", "confidence"):
        val = prediction.get(key)
        if val is not None:
            f = float(val)
            nums.add(f)
            nums.add(f * 100.0)

    drivers_obj = prediction.get("drivers")
    if isinstance(drivers_obj, dict):
        top_drivers = drivers_obj.get("top_drivers", [])
    elif isinstance(drivers_obj, list):
        top_drivers = drivers_obj
    else:
        top_drivers = []

    for drv in top_drivers:
        if isinstance(drv, dict):
            for k in ("value", "shap"):
                if drv.get(k) is not None:
                    nums.add(float(drv[k]))

    closes_src = last_5_closes if last_5_closes is not None else prediction.get("last_5_closes")
    if closes_src:
        for item in closes_src:
            if isinstance(item, (tuple, list)) and len(item) >= 2 and item[1] is not None:
                nums.add(float(item[1]))
            elif isinstance(item, dict) and item.get("close") is not None:
                nums.add(float(item["close"]))
    return nums


def validate_nifty_narrative(
    obj: dict[str, Any] | NiftyNarrative,
    prediction: dict[str, Any],
    last_5_closes: list[tuple[Any, float]] | None = None,
) -> ValidationReport:
    """
    Validate a NiftyNarrative payload against the model prediction row:
    pydantic schema, numeric grounding, direction alignment, 'no clear edge'
    band (|prob_up - 0.5| < 0.03), 'probabilistic' caveat, and banned phrases.
    """
    errors: list[str] = []

    if isinstance(obj, NiftyNarrative):
        model = obj
    else:
        try:
            model = NiftyNarrative.model_validate(obj)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
                errors.append(f"schema_error: {loc}: {err.get('msg', 'invalid')}")
            return ValidationReport(ok=False, errors=errors)

    for fname, val in (
        ("headline", model.headline),
        ("explanation", model.explanation),
        ("caveat", model.caveat),
    ):
        if not val.strip():
            errors.append(f"empty_field: {fname} must be non-empty")

    prob_up = float(prediction["prob_up"])
    prose = f"{model.headline} {model.explanation}"

    up_match = _UP_WORD_RE.search(prose)
    down_match = _DOWN_WORD_RE.search(prose)
    if prob_up > 0.5:
        if down_match:
            errors.append(
                f"direction_mismatch: contradicting downward word {down_match.group(0)!r} when prob_up={prob_up:.4f} > 0.5"
            )
        if not up_match:
            errors.append(
                f"direction_mismatch: missing upward direction wording when prob_up={prob_up:.4f} > 0.5"
            )
    elif prob_up < 0.5:
        if up_match:
            errors.append(
                f"direction_mismatch: contradicting upward word {up_match.group(0)!r} when prob_up={prob_up:.4f} < 0.5"
            )
        if not down_match:
            errors.append(
                f"direction_mismatch: missing downward direction wording when prob_up={prob_up:.4f} < 0.5"
            )

    all_text = f"{model.headline} {model.explanation} {model.caveat}"
    if abs(prob_up - 0.5) < 0.03 and "no clear edge" not in all_text.lower():
        errors.append(
            f"missing_no_clear_edge: |prob_up - 0.5|={abs(prob_up - 0.5):.4f} < 0.03 requires phrase 'no clear edge'"
        )

    if "probabilistic" not in model.caveat.lower():
        errors.append("missing_probabilistic_caveat: caveat must contain 'probabilistic'")

    allowed_nums = _numbers_in_nifty_prediction(prediction, last_5_closes=last_5_closes)
    for fname, field_text in (
        ("headline", model.headline),
        ("explanation", model.explanation),
        ("caveat", model.caveat),
    ):
        scrubbed = _NIFTY_50_RE.sub("NIFTY", field_text)
        for raw_tok, val in _extract_numbers(scrubbed):
            if not _is_number_grounded(val, raw_tok, allowed_nums):
                errors.append(
                    f"ungrounded_number: {raw_tok} in {fname} is not grounded in prediction context"
                )

    for phrase, pattern in _BANNED_PATTERNS:
        if pattern.search(all_text):
            errors.append(f"banned_phrase: contains forbidden phrase {phrase!r}")

    return ValidationReport(ok=len(errors) == 0, errors=errors)
