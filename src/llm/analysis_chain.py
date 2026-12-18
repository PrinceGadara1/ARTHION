"""
src/llm/analysis_chain.py

End-to-end grounded stock-analysis chain with Redis caching, daily budget cap,
call pacing, one-shot validation retry, SEBI disclaimer injection, and
TimescaleDB persistence (Step 2.4-S7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import re
import time
from typing import Any, Callable

import pandas as pd
from sqlalchemy import text

import config.settings as settings
from src.database import redis_cache
from src.database.data_store import DataStore
from src.llm.client import LLMClient, get_client
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from src.llm.schemas import StockAnalysis
from src.llm.validate import validate_analysis
from src.rag.context_builder import AnalysisContext, build_context, input_hash
from src.utils.logger import get_logger

logger = get_logger(__name__)

_BRACKETED_ID_RE = re.compile(r"^\[(A\d+)\]$")
_COUNTER_TTL_SECONDS = 2 * 86400
_LOCAL_DAILY_CALLS: dict[str, int] = {}
_LAST_CALL_MONOTONIC: float | None = None


@dataclass
class AnalysisResult:
    """Outcome of running the grounded analysis chain for one stock on day `ds`."""

    symbol: str
    trade_date: str
    prompt_version: str
    model: str = ""
    status: str = "failed"
    cached: bool = False
    stance: str | None = None
    confidence_pct: float | None = None
    macro_context: str | None = None
    company_developments: str | None = None
    risk_adjusted_view: str | None = None
    key_risks: list[str] | None = None
    cited_articles: dict[str, str] | None = None
    disclaimer: str = field(default_factory=lambda: settings.SEBI_DISCLAIMER)
    input_hash: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    errors: list[str] = field(default_factory=list)

    def to_row(self) -> dict[str, Any]:
        """Convert into a dict matching the `stock_analysis` table schema."""
        return {
            "symbol": self.symbol,
            "trade_date": self.trade_date,
            "prompt_version": self.prompt_version,
            "model": self.model,
            "status": self.status,
            "stance": self.stance,
            "confidence_pct": self.confidence_pct,
            "macro_context": self.macro_context,
            "company_developments": self.company_developments,
            "risk_adjusted_view": self.risk_adjusted_view,
            "key_risks": self.key_risks,
            "cited_articles": self.cited_articles,
            "disclaimer": self.disclaimer,
            "input_hash": self.input_hash,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "errors": list(self.errors),
        }


def _normalize_symbol(symbol: str) -> str:
    clean = str(symbol).strip().upper()
    if clean.endswith((".NS", ".BO")):
        clean = clean[:-3]
    return clean


def _normalize_cid(cid: str) -> str:
    stripped = cid.strip()
    m = _BRACKETED_ID_RE.match(stripped)
    return m.group(1) if m else stripped


def _resolve_cache(cache: Any | None) -> Any | None:
    if cache is not None:
        return cache
    try:
        return redis_cache.get_client()
    except Exception as exc:
        logger.warning("Redis unavailable (%s); continuing without cache", exc)
        return None


def _cache_get_json(cache: Any | None, key: str) -> dict[str, Any] | None:
    if cache is None:
        return None
    try:
        raw = cache.get(key)
    except Exception as exc:
        logger.warning("Redis GET failed for %s (%s); continuing without cache", key, exc)
        return None
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        logger.warning("Corrupt JSON in Redis key %s (%s); ignoring cache entry", key, exc)
        return None


def _cache_set_json(cache: Any | None, key: str, payload: dict[str, Any], ttl_s: int) -> None:
    if cache is None:
        return
    encoded = json.dumps(payload)
    try:
        cache.set(key, encoded, ex=ttl_s)
    except TypeError:
        try:
            cache.set(key, encoded)
            if hasattr(cache, "expire"):
                cache.expire(key, ttl_s)
        except Exception as exc:
            logger.warning("Redis SET failed for %s (%s); continuing without cache", key, exc)
    except Exception as exc:
        logger.warning("Redis SET failed for %s (%s); continuing without cache", key, exc)


def _get_daily_calls(cache: Any | None, ds: str) -> int:
    counter_key = f"llm_calls:{ds}"
    if cache is not None:
        try:
            raw = cache.get(counter_key)
            if raw is None:
                return 0
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return int(raw)
        except Exception as exc:
            logger.warning("Redis counter read failed for %s (%s); using local counter", counter_key, exc)
    return _LOCAL_DAILY_CALLS.get(ds, 0)


def _incr_daily_calls(cache: Any | None, ds: str) -> int:
    counter_key = f"llm_calls:{ds}"
    if cache is not None:
        try:
            new_val = int(cache.incr(counter_key))
            if new_val == 1 and hasattr(cache, "expire"):
                cache.expire(counter_key, _COUNTER_TTL_SECONDS)
            _LOCAL_DAILY_CALLS[ds] = max(_LOCAL_DAILY_CALLS.get(ds, 0) + 1, new_val)
            return new_val
        except Exception as exc:
            logger.warning("Redis INCR failed for %s (%s); using local counter", counter_key, exc)
    _LOCAL_DAILY_CALLS[ds] = _LOCAL_DAILY_CALLS.get(ds, 0) + 1
    return _LOCAL_DAILY_CALLS[ds]


def _pace_llm_call() -> None:
    global _LAST_CALL_MONOTONIC
    min_gap = float(settings.LLM_MIN_SECONDS_BETWEEN_CALLS)
    if min_gap > 0 and _LAST_CALL_MONOTONIC is not None:
        elapsed = time.monotonic() - _LAST_CALL_MONOTONIC
        if elapsed < min_gap:
            time.sleep(min_gap - elapsed)


def _mark_call_finished() -> None:
    global _LAST_CALL_MONOTONIC
    _LAST_CALL_MONOTONIC = time.monotonic()


def _safe_upsert(store: Any | None, result: AnalysisResult) -> None:
    if store is None or not hasattr(store, "upsert_analysis"):
        return
    try:
        store.upsert_analysis(result.to_row())
    except Exception as exc:
        logger.error(
            "Failed to upsert stock_analysis for %s on %s: %s",
            result.symbol,
            result.trade_date,
            exc,
        )
        result.status = "failed"
        result.errors.append(f"db_upsert_error: {type(exc).__name__}: {exc}")


def _build_retry_prompt(user_prompt: str, errors: list[str]) -> str:
    bullet_errors = "\n".join(f"- {err}" for err in errors)
    return (
        f"{user_prompt}\n\n"
        "Your previous JSON response failed validation with the following errors:\n"
        f"{bullet_errors}\n"
        "Fix every error above and return ONLY a valid JSON object matching the StockAnalysis schema."
    )


def _build_success_result(
    ctx: AnalysisContext,
    parsed_data: dict[str, Any],
    model_name: str,
    prompt_version: str,
    ctx_hash: str,
    tokens_in: int,
    tokens_out: int,
) -> AnalysisResult:
    validated = StockAnalysis.model_validate(parsed_data)
    id_to_url = {cid: hit.url for cid, hit in ctx.cited_articles()}
    cited_map: dict[str, str] = {}
    for cid in validated.cited_article_ids:
        norm = _normalize_cid(cid)
        if norm in id_to_url:
            cited_map[norm] = id_to_url[norm]

    return AnalysisResult(
        symbol=ctx.symbol,
        trade_date=ctx.ds,
        prompt_version=prompt_version,
        model=model_name,
        status="ok",
        cached=False,
        stance=validated.stance,
        confidence_pct=float(validated.confidence_pct),
        macro_context=validated.macro_context.strip(),
        company_developments=validated.company_developments.strip(),
        risk_adjusted_view=validated.risk_adjusted_view.strip(),
        key_risks=list(validated.key_risks),
        cited_articles=cited_map,
        disclaimer=settings.SEBI_DISCLAIMER,
        input_hash=ctx_hash,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        errors=[],
    )


def analyze_symbol(
    symbol: str,
    ds: str,
    *,
    store: Any | None = None,
    client: LLMClient | None = None,
    cache: Any | None = None,
    force: bool = False,
    context_builder: Callable[..., AnalysisContext] = build_context,
) -> AnalysisResult:
    """
    Run the grounded LLM analysis chain for one symbol on `ds`.

    Pipeline-safe: catches all exceptions and returns `AnalysisResult(status='failed')`
    instead of raising.
    """
    clean_sym = _normalize_symbol(symbol)
    prompt_ver = settings.PROMPT_VERSION
    default_model = getattr(client, "model", None) or settings.LLM_MODEL
    own_store = store is None
    active_store = store

    try:
        if own_store:
            active_store = DataStore()
        active_cache = _resolve_cache(cache)

        ctx = context_builder(clean_sym, ds, store=active_store)
        ctx_hash = input_hash(ctx, prompt_version=prompt_ver)
        cache_key = f"analysis:{ctx_hash}"

        if not force:
            cached_payload = _cache_get_json(active_cache, cache_key)
            if cached_payload and cached_payload.get("status") == "ok":
                logger.info(
                    "analyze_symbol(%s, %s): cache hit key=%s",
                    clean_sym,
                    ctx.ds,
                    cache_key[:24],
                )
                cached_res = AnalysisResult(
                    symbol=clean_sym,
                    trade_date=ctx.ds,
                    prompt_version=prompt_ver,
                    model=str(cached_payload.get("model") or default_model),
                    status="ok",
                    cached=True,
                    stance=cached_payload.get("stance"),
                    confidence_pct=cached_payload.get("confidence_pct"),
                    macro_context=cached_payload.get("macro_context"),
                    company_developments=cached_payload.get("company_developments"),
                    risk_adjusted_view=cached_payload.get("risk_adjusted_view"),
                    key_risks=cached_payload.get("key_risks"),
                    cited_articles=cached_payload.get("cited_articles"),
                    disclaimer=settings.SEBI_DISCLAIMER,
                    input_hash=ctx_hash,
                    tokens_in=0,
                    tokens_out=0,
                    errors=[],
                )
                _safe_upsert(active_store, cached_res)
                return cached_res

        daily_cap = int(settings.LLM_DAILY_MAX_CALLS)
        if _get_daily_calls(active_cache, ctx.ds) >= daily_cap:
            logger.warning(
                "analyze_symbol(%s, %s): daily call cap (%d) reached; skipping",
                clean_sym,
                ctx.ds,
                daily_cap,
            )
            skipped = AnalysisResult(
                symbol=clean_sym,
                trade_date=ctx.ds,
                prompt_version=prompt_ver,
                model=default_model,
                status="skipped",
                disclaimer=settings.SEBI_DISCLAIMER,
                input_hash=ctx_hash,
                errors=["daily_call_cap_reached"],
            )
            _safe_upsert(active_store, skipped)
            return skipped

        active_client = client if client is not None else get_client()
        model_name = getattr(active_client, "model", None) or default_model
        user_prompt = build_user_prompt(ctx)

        total_tokens_in = 0
        total_tokens_out = 0
        last_errors: list[str] = []

        for attempt in range(2):
            if attempt == 1:
                if _get_daily_calls(active_cache, ctx.ds) >= daily_cap:
                    skipped = AnalysisResult(
                        symbol=clean_sym,
                        trade_date=ctx.ds,
                        prompt_version=prompt_ver,
                        model=model_name,
                        status="skipped",
                        disclaimer=settings.SEBI_DISCLAIMER,
                        input_hash=ctx_hash,
                        tokens_in=total_tokens_in,
                        tokens_out=total_tokens_out,
                        errors=["daily_call_cap_reached", *last_errors],
                    )
                    _safe_upsert(active_store, skipped)
                    return skipped
                prompt_to_send = _build_retry_prompt(user_prompt, last_errors)
            else:
                prompt_to_send = user_prompt

            _pace_llm_call()
            _incr_daily_calls(active_cache, ctx.ds)
            llm_res = active_client.complete_json(
                system=SYSTEM_PROMPT,
                user=prompt_to_send,
                schema_name="StockAnalysis",
                json_schema=StockAnalysis,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            )
            _mark_call_finished()

            model_name = llm_res.model or model_name
            total_tokens_in += int(llm_res.tokens_in or 0)
            total_tokens_out += int(llm_res.tokens_out or 0)

            if llm_res.error == "daily_quota":
                skipped = AnalysisResult(
                    symbol=clean_sym,
                    trade_date=ctx.ds,
                    prompt_version=prompt_ver,
                    model=model_name,
                    status="skipped",
                    disclaimer=settings.SEBI_DISCLAIMER,
                    input_hash=ctx_hash,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    errors=["daily_quota"],
                )
                _safe_upsert(active_store, skipped)
                return skipped

            if llm_res.error == "missing_api_key":
                failed = AnalysisResult(
                    symbol=clean_sym,
                    trade_date=ctx.ds,
                    prompt_version=prompt_ver,
                    model=model_name,
                    status="failed",
                    disclaimer=settings.SEBI_DISCLAIMER,
                    input_hash=ctx_hash,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    errors=["missing_api_key"],
                )
                _safe_upsert(active_store, failed)
                return failed

            if llm_res.error is not None or llm_res.data is None:
                last_errors = [llm_res.error or "empty_llm_response"]
                logger.warning(
                    "analyze_symbol(%s, %s) attempt %d LLM error: %s",
                    clean_sym,
                    ctx.ds,
                    attempt + 1,
                    last_errors[0],
                )
                continue

            report = validate_analysis(llm_res.data, ctx)
            if report.ok:
                ok_res = _build_success_result(
                    ctx=ctx,
                    parsed_data=llm_res.data,
                    model_name=model_name,
                    prompt_version=prompt_ver,
                    ctx_hash=ctx_hash,
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                )
                cache_ttl = max(1, int(settings.ANALYSIS_CACHE_TTL_DAYS)) * 86400
                _cache_set_json(active_cache, cache_key, ok_res.to_row(), cache_ttl)
                _safe_upsert(active_store, ok_res)
                return ok_res

            last_errors = list(report.errors)
            logger.warning(
                "analyze_symbol(%s, %s) attempt %d failed validation (%d errors)",
                clean_sym,
                ctx.ds,
                attempt + 1,
                len(last_errors),
            )

        failed = AnalysisResult(
            symbol=clean_sym,
            trade_date=ctx.ds,
            prompt_version=prompt_ver,
            model=model_name,
            status="failed",
            disclaimer=settings.SEBI_DISCLAIMER,
            input_hash=ctx_hash,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            errors=last_errors or ["validation_failed"],
        )
        _safe_upsert(active_store, failed)
        return failed

    except Exception as exc:
        logger.error(
            "analyze_symbol(%s, %s) unexpected failure: %s",
            clean_sym,
            ds,
            exc,
        )
        failed = AnalysisResult(
            symbol=clean_sym,
            trade_date=ds,
            prompt_version=prompt_ver,
            model=default_model,
            status="failed",
            disclaimer=settings.SEBI_DISCLAIMER,
            errors=[f"{type(exc).__name__}: {exc}"],
        )
        _safe_upsert(active_store, failed)
        return failed
    finally:
        if own_store and active_store is not None and hasattr(active_store, "close"):
            active_store.close()


def _symbols_with_signal_on_ds(store: Any, ds: str) -> list[str]:
    ds_date = datetime.strptime(ds.strip(), "%Y-%m-%d").date()

    if hasattr(store, "_engine") and getattr(store, "_engine", None) is not None:
        stmt = text(
            """
            SELECT DISTINCT symbol
            FROM trading_signals
            WHERE trade_date = :ds
            ORDER BY symbol
            """
        )
        with store._engine.connect() as conn:
            rows = conn.execute(stmt, {"ds": ds_date}).scalars().all()
        return [str(s).strip().upper() for s in rows if str(s).strip()]

    if hasattr(store, "get_latest_signals"):
        df = store.get_latest_signals()
        if isinstance(df, pd.DataFrame) and not df.empty:
            work = df.copy()
            work["_td"] = pd.to_datetime(work["trade_date"]).dt.date
            matched = work[work["_td"] == ds_date]["symbol"].dropna().astype(str)
            return sorted({_normalize_symbol(s) for s in matched if s.strip()})

    return []


def analyze_all(
    ds: str,
    *,
    store: Any | None = None,
    client: LLMClient | None = None,
    cache: Any | None = None,
    force: bool = False,
    context_builder: Callable[..., AnalysisContext] = build_context,
) -> dict[str, int]:
    """
    Run `analyze_symbol` across all symbols that have a trading signal on `ds`.

    Returns summary `{ok, failed, skipped, cached, tokens_in, tokens_out}`.
    """
    summary = {
        "ok": 0,
        "failed": 0,
        "skipped": 0,
        "cached": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }

    own_store = store is None
    active_store = store
    try:
        if own_store:
            active_store = DataStore()
        active_cache = _resolve_cache(cache)
        active_client = client if client is not None else get_client()

        symbols = _symbols_with_signal_on_ds(active_store, ds)
        if not symbols:
            logger.info("analyze_all(%s): no symbols with trading_signals on %s", ds, ds)
            return summary

        daily_quota_exhausted = False
        prompt_ver = settings.PROMPT_VERSION
        default_model = getattr(active_client, "model", None) or settings.LLM_MODEL

        for sym in symbols:
            if daily_quota_exhausted:
                skipped = AnalysisResult(
                    symbol=sym,
                    trade_date=ds,
                    prompt_version=prompt_ver,
                    model=default_model,
                    status="skipped",
                    disclaimer=settings.SEBI_DISCLAIMER,
                    errors=["daily_quota"],
                )
                _safe_upsert(active_store, skipped)
                summary["skipped"] += 1
                continue

            res = analyze_symbol(
                sym,
                ds,
                store=active_store,
                client=active_client,
                cache=active_cache,
                force=force,
                context_builder=context_builder,
            )
            if res.status in ("ok", "failed", "skipped"):
                summary[res.status] += 1
            else:
                summary["failed"] += 1

            if res.cached:
                summary["cached"] += 1
            summary["tokens_in"] += int(res.tokens_in or 0)
            summary["tokens_out"] += int(res.tokens_out or 0)

            if res.status == "skipped" and "daily_quota" in res.errors:
                daily_quota_exhausted = True

        logger.info("analyze_all(%s): %s", ds, summary)
        return summary
    except Exception as exc:
        logger.error("analyze_all(%s) failed: %s", ds, exc)
        return summary
    finally:
        if own_store and active_store is not None and hasattr(active_store, "close"):
            active_store.close()
