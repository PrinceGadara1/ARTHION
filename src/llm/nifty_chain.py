"""
src/llm/nifty_chain.py

Plain-English NIFTY narrative generation chain with Redis caching, daily budget
check, pacing, one-shot validation retry, SEBI disclaimer injection, and
TimescaleDB persistence into `nifty_predictions.narrative` (Step 2.4-S10).
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Any

import pandas as pd

import config.settings as settings
from src.database.data_store import DataStore
from src.forecasting.dataset import load_index
from src.llm.analysis_chain import (
    _cache_get_json,
    _cache_set_json,
    _get_daily_calls,
    _incr_daily_calls,
    _mark_call_finished,
    _pace_llm_call,
    _resolve_cache,
)
from src.llm.client import LLMClient, get_client
from src.llm.prompts import NIFTY_SYSTEM_PROMPT, build_nifty_prompt
from src.llm.schemas import NiftyNarrative
from src.llm.validate import validate_nifty_narrative
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_last_5_closes(
    ds: str,
    index_df: pd.DataFrame | None = None,
) -> list[tuple[str, float]]:
    target_d = datetime.strptime(ds.strip(), "%Y-%m-%d").date()
    try:
        df = index_df.copy() if index_df is not None else load_index()
    except Exception as exc:
        logger.warning("Could not load NIFTY index closes for narrative (%s)", exc)
        return []

    if df is None or df.empty:
        return []
    work = df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    work = work.dropna(subset=["trade_date", "close"])
    work = work[work["trade_date"] < target_d].sort_values("trade_date", kind="mergesort")
    tail = work.tail(5)
    return [(d.isoformat(), round(float(c), 2)) for d, c in zip(tail["trade_date"], tail["close"])]


def _prediction_hash(
    ds: str,
    prediction: dict[str, Any],
    prompt_version: str,
    last_5_closes: list[tuple[str, float]],
) -> str:
    payload = {
        "ds": ds,
        "model_version": str(prediction.get("model_version") or ""),
        "prompt_version": prompt_version,
        "prob_up": round(float(prediction["prob_up"]), 6),
        "prob_std": round(float(prediction["prob_std"]), 6),
        "direction": str(prediction["direction"]).strip().upper(),
        "drivers": prediction.get("drivers"),
        "last_5_closes": last_5_closes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_nifty_retry_prompt(user_prompt: str, errors: list[str]) -> str:
    bullets = "\n".join(f"- {e}" for e in errors)
    return (
        f"{user_prompt}\n\n"
        "Your previous JSON response failed validation with these errors:\n"
        f"{bullets}\n"
        "Fix every listed error and return ONLY valid JSON matching NiftyNarrative."
    )


def _persist_narrative(store: Any | None, prediction: dict[str, Any], narrative: dict[str, Any] | None) -> None:
    if store is None or not hasattr(store, "upsert_nifty_prediction"):
        return
    try:
        updated = dict(prediction)
        updated["narrative"] = narrative
        store.upsert_nifty_prediction(updated)
    except Exception as exc:
        logger.error("Failed to persist NIFTY narrative for %s: %s", prediction.get("trade_date"), exc)


def narrate_nifty(
    ds: str,
    store: Any | None = None,
    client: LLMClient | None = None,
    cache: Any | None = None,
    *,
    force: bool = False,
    index_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Generate, validate, cache, and store the plain-English NiftyNarrative for `ds`.
    Pipeline-safe: never raises; leaves `nifty_predictions.narrative` NULL on failure.
    """
    prompt_ver = settings.PROMPT_VERSION
    own_store = store is None
    active_store = store
    prediction: dict[str, Any] | None = None

    try:
        if own_store:
            active_store = DataStore()
        active_cache = _resolve_cache(cache)

        pred_df = active_store.get_latest_nifty_prediction(trade_date=ds)
        if pred_df is None or pred_df.empty:
            logger.warning("narrate_nifty(%s): no nifty_predictions row found for %s", ds, ds)
            return {
                "trade_date": ds,
                "status": "failed",
                "cached": False,
                "narrative": None,
                "tokens_in": 0,
                "tokens_out": 0,
                "errors": ["missing_nifty_prediction"],
            }

        prediction = pred_df.iloc[0].to_dict()
        last_5_closes = _load_last_5_closes(ds, index_df=index_df)
        pred_hash = _prediction_hash(ds, prediction, prompt_ver, last_5_closes)
        cache_key = f"nifty_narrative:{pred_hash}"

        if not force:
            cached_payload = _cache_get_json(active_cache, cache_key)
            if cached_payload and isinstance(cached_payload.get("narrative"), dict):
                narrative_out = dict(cached_payload["narrative"])
                narrative_out["disclaimer"] = settings.SEBI_DISCLAIMER
                _persist_narrative(active_store, prediction, narrative_out)
                logger.info("narrate_nifty(%s): cache hit key=%s", ds, cache_key[:26])
                return {
                    "trade_date": ds,
                    "status": "ok",
                    "cached": True,
                    "narrative": narrative_out,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "input_hash": pred_hash,
                    "errors": [],
                }

        daily_cap = int(settings.LLM_DAILY_MAX_CALLS)
        if _get_daily_calls(active_cache, ds) >= daily_cap:
            _persist_narrative(active_store, prediction, None)
            return {
                "trade_date": ds,
                "status": "skipped",
                "cached": False,
                "narrative": None,
                "tokens_in": 0,
                "tokens_out": 0,
                "input_hash": pred_hash,
                "errors": ["daily_call_cap_reached"],
            }

        active_client = client if client is not None else get_client()
        model_name = getattr(active_client, "model", None) or settings.LLM_MODEL
        user_prompt = build_nifty_prompt(prediction, last_5_closes=last_5_closes)

        total_in = 0
        total_out = 0
        last_errors: list[str] = []

        for attempt in range(2):
            if attempt == 1:
                if _get_daily_calls(active_cache, ds) >= daily_cap:
                    _persist_narrative(active_store, prediction, None)
                    return {
                        "trade_date": ds,
                        "status": "skipped",
                        "cached": False,
                        "narrative": None,
                        "tokens_in": total_in,
                        "tokens_out": total_out,
                        "input_hash": pred_hash,
                        "errors": ["daily_call_cap_reached", *last_errors],
                    }
                prompt_to_send = _build_nifty_retry_prompt(user_prompt, last_errors)
            else:
                prompt_to_send = user_prompt

            _pace_llm_call()
            _incr_daily_calls(active_cache, ds)
            llm_res = active_client.complete_json(
                system=NIFTY_SYSTEM_PROMPT,
                user=prompt_to_send,
                schema_name="NiftyNarrative",
                json_schema=NiftyNarrative,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            )
            _mark_call_finished()

            model_name = llm_res.model or model_name
            total_in += int(llm_res.tokens_in or 0)
            total_out += int(llm_res.tokens_out or 0)

            if llm_res.error == "daily_quota":
                _persist_narrative(active_store, prediction, None)
                return {
                    "trade_date": ds,
                    "status": "skipped",
                    "cached": False,
                    "narrative": None,
                    "tokens_in": total_in,
                    "tokens_out": total_out,
                    "input_hash": pred_hash,
                    "errors": ["daily_quota"],
                }

            if llm_res.error == "missing_api_key":
                _persist_narrative(active_store, prediction, None)
                return {
                    "trade_date": ds,
                    "status": "failed",
                    "cached": False,
                    "narrative": None,
                    "tokens_in": total_in,
                    "tokens_out": total_out,
                    "input_hash": pred_hash,
                    "errors": ["missing_api_key"],
                }

            if llm_res.error is not None or llm_res.data is None:
                last_errors = [llm_res.error or "empty_llm_response"]
                continue

            report = validate_nifty_narrative(
                llm_res.data,
                prediction,
                last_5_closes=last_5_closes,
            )
            if report.ok:
                validated = NiftyNarrative.model_validate(llm_res.data)
                narrative_payload = {
                    **validated.model_dump(),
                    "disclaimer": settings.SEBI_DISCLAIMER,
                    "model": model_name,
                    "prompt_version": prompt_ver,
                }
                ttl_s = max(1, int(settings.ANALYSIS_CACHE_TTL_DAYS)) * 86400
                _cache_set_json(
                    active_cache,
                    cache_key,
                    {"narrative": narrative_payload},
                    ttl_s,
                )
                _persist_narrative(active_store, prediction, narrative_payload)
                return {
                    "trade_date": ds,
                    "status": "ok",
                    "cached": False,
                    "narrative": narrative_payload,
                    "tokens_in": total_in,
                    "tokens_out": total_out,
                    "input_hash": pred_hash,
                    "errors": [],
                }

            last_errors = list(report.errors)

        _persist_narrative(active_store, prediction, None)
        return {
            "trade_date": ds,
            "status": "failed",
            "cached": False,
            "narrative": None,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "input_hash": pred_hash,
            "errors": last_errors or ["validation_failed"],
        }
    except Exception as exc:
        logger.error("narrate_nifty(%s) unexpected error: %s", ds, exc)
        if prediction is not None:
            _persist_narrative(active_store, prediction, None)
        return {
            "trade_date": ds,
            "status": "failed",
            "cached": False,
            "narrative": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    finally:
        if own_store and active_store is not None and hasattr(active_store, "close"):
            active_store.close()
