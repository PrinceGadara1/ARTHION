"""
src/api/services/analysis_service.py

On-demand LLM stock analysis task queuing, Redis-backed status/dedupe,
hourly per-client cap (5/hr), and lazy sync worker execution.
Never import ``src.llm.analysis_chain``, ``torch``, or ``chromadb`` at module import time.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, HTTPException

from config import settings
from config.settings import SIGNAL_HORIZON_DAYS
from src.api.rate_limit import check_rate_limit
from src.api.schemas import (
    AnalysisGenerateResponse,
    AnalysisTaskStatusResponse,
    analysis_df_to_summary,
    coerce_optional_date,
    coerce_optional_datetime,
)
from src.database import redis_cache
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

TASK_TTL_SECONDS = 3600
ANALYSIS_HOURLY_LIMIT = 5
ANALYSIS_HOURLY_WINDOW_SECONDS = 3600


def _task_key(task_id: str) -> str:
    return f"analysis_task:{task_id}"


def _lock_key(symbol: str) -> str:
    return f"analysis_lock:{symbol}"


def _decode_redis_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def _decode_redis_hash(raw: dict[Any, Any]) -> dict[str, str]:
    return {_decode_redis_value(k): _decode_redis_value(v) for k, v in raw.items()}


def _now_iso(clock: Callable[[], float]) -> str:
    return datetime.fromtimestamp(float(clock()), tz=timezone.utc).isoformat()


def _parse_task_ds(raw_ds: str | None) -> date | None:
    cleaned = (raw_ds or "").strip()
    if not cleaned:
        return None
    ts = pd.to_datetime(cleaned, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def _format_worker_error(status: str, errors: list[str] | None) -> str:
    errs = [str(e) for e in (errors or []) if str(e).strip()]
    if any(code in errs for code in ("daily_call_cap_reached", "daily_quota")):
        return "LLM daily call budget exhausted"
    if "missing_api_key" in errs:
        return "GEMINI_API_KEY is not configured"
    if errs:
        return "; ".join(errs)[:300]
    return f"Analysis ended with status={status}"


def run_analysis_worker(
    task_id: str,
    symbol: str,
    ds: str,
    *,
    redis_factory: Callable[[], Any] | None = None,
    store_factory: Callable[[], Any] | None = None,
    clock: Callable[[], float] | None = None,
) -> None:
    """
    Plain synchronous BackgroundTasks worker that imports ``analyze_symbol`` lazily,
    runs analysis for ``(symbol, ds)``, updates Redis hash state, and releases the lock.
    """
    active_clock = clock or time.time
    redis_client = (redis_factory or redis_cache.get_client)()
    task_key = _task_key(task_id)
    lock_key = _lock_key(symbol)

    redis_client.hset(
        task_key,
        mapping={"status": "running", "updated_at": _now_iso(active_clock)},
    )
    redis_client.expire(task_key, TASK_TTL_SECONDS)

    worker_store: Any | None = None
    try:
        # Lazy import keeps FastAPI startup free of chromadb/torch imports.
        from src.llm.analysis_chain import analyze_symbol

        worker_store = (store_factory or DataStore)()
        res = analyze_symbol(symbol, ds, store=worker_store, cache=redis_client)

        if res.status == "ok":
            # Cache hits in analyze_symbol skip DB upsert; sync DB so a prior failed row is healed.
            if (
                getattr(res, "cached", False)
                and hasattr(res, "to_row")
                and hasattr(worker_store, "upsert_analysis")
            ):
                worker_store.upsert_analysis(res.to_row())
            done_mapping: dict[str, str] = {
                "status": "done",
                "error": "",
                "updated_at": _now_iso(active_clock),
            }
            res_prompt_version = getattr(res, "prompt_version", None)
            if isinstance(res_prompt_version, str) and res_prompt_version.strip():
                done_mapping["prompt_version"] = res_prompt_version.strip()
            redis_client.hset(
                task_key,
                mapping=done_mapping,
            )
        else:
            err_msg = _format_worker_error(res.status, res.errors)
            redis_client.hset(
                task_key,
                mapping={
                    "status": "failed",
                    "error": err_msg,
                    "updated_at": _now_iso(active_clock),
                },
            )
    except Exception as exc:
        logger.exception("Analysis worker failed for task=%s symbol=%s: %s", task_id, symbol, exc)
        short_err = f"{type(exc).__name__}: {exc}"[:300]
        redis_client.hset(
            task_key,
            mapping={
                "status": "failed",
                "error": short_err,
                "updated_at": _now_iso(active_clock),
            },
        )
    finally:
        redis_client.expire(task_key, TASK_TTL_SECONDS)
        if worker_store is not None and hasattr(worker_store, "close"):
            try:
                worker_store.close()
            except Exception as exc:
                logger.warning("Failed closing analysis worker DataStore: %s", exc)
        try:
            if _decode_redis_value(redis_client.get(lock_key)) == task_id:
                redis_client.delete(lock_key)
        except Exception as exc:
            logger.warning("Failed releasing analysis lock %s: %s", lock_key, exc)


class AnalysisService:
    """Service managing on-demand analysis queuing, dedupe, and status lookup."""

    def __init__(
        self,
        store: DataStore,
        redis_client: Any,
        *,
        redis_factory: Callable[[], Any] | None = None,
        store_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._store = store
        self._redis = redis_client
        self._redis_factory = redis_factory or (lambda: redis_client)
        self._store_factory = store_factory
        self._clock = clock or time.time

    def _latest_signal_ds(self, symbol: str) -> str:
        df = self._store.get_latest_signals(symbol)
        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No signal for {symbol}")

        selected = df
        if "horizon_days" in selected.columns:
            preferred = selected[selected["horizon_days"] == SIGNAL_HORIZON_DAYS]
            if not preferred.empty:
                selected = preferred
        if "trade_date" in selected.columns:
            selected = selected.sort_values("trade_date", ascending=False)

        t_date = coerce_optional_date(selected.iloc[0].to_dict().get("trade_date"))
        if t_date is None:
            raise HTTPException(status_code=404, detail=f"No signal for {symbol}")
        return t_date.isoformat()

    def enqueue_generation(
        self,
        symbol: str,
        *,
        client_id: str,
        background_tasks: BackgroundTasks,
    ) -> AnalysisGenerateResponse:
        """
        Validate signal existence (for `ds`), enforce 5/hr per-client cap,
        deduplicate active symbol tasks via Redis SET NX, and queue worker.
        """
        clean_sym = symbol.strip().upper().removesuffix(".NS")
        ds = self._latest_signal_ds(clean_sym)

        allowed, _remaining, reset_at, retry_after = check_rate_limit(
            self._redis,
            namespace="rl_analysis",
            client_id=client_id,
            limit=ANALYSIS_HOURLY_LIMIT,
            window_seconds=ANALYSIS_HOURLY_WINDOW_SECONDS,
            now=float(self._clock()),
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Analysis generation rate limit exceeded (5 per hour)",
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(ANALYSIS_HOURLY_LIMIT),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_at),
                },
            )

        new_task_id = str(uuid.uuid4())
        lock_key = _lock_key(clean_sym)
        acquired = bool(self._redis.set(lock_key, new_task_id, nx=True, ex=TASK_TTL_SECONDS))
        if not acquired:
            existing_id = _decode_redis_value(self._redis.get(lock_key))
            if existing_id:
                existing_data = _decode_redis_hash(self._redis.hgetall(_task_key(existing_id)))
                existing_status = existing_data.get("status", "")
                if existing_status in ("queued", "running"):
                    return AnalysisGenerateResponse(task_id=existing_id, status=existing_status)
            self._redis.set(lock_key, new_task_id, ex=TASK_TTL_SECONDS)

        now_iso = _now_iso(self._clock)
        prompt_version = str(getattr(settings, "PROMPT_VERSION", "") or "").strip()
        task_key = _task_key(new_task_id)
        task_mapping: dict[str, str] = {
            "task_id": new_task_id,
            "symbol": clean_sym,
            "ds": ds,
            "status": "queued",
            "error": "",
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        if prompt_version:
            task_mapping["prompt_version"] = prompt_version
        self._redis.hset(
            task_key,
            mapping=task_mapping,
        )
        self._redis.expire(task_key, TASK_TTL_SECONDS)

        background_tasks.add_task(
            run_analysis_worker,
            new_task_id,
            clean_sym,
            ds,
            redis_factory=self._redis_factory,
            store_factory=self._store_factory,
            clock=self._clock,
        )
        return AnalysisGenerateResponse(task_id=new_task_id, status="queued")

    def get_status(self, task_id: str) -> AnalysisTaskStatusResponse:
        """Fetch task state from Redis and attach the task's exact analysis when done."""
        raw = self._redis.hgetall(_task_key(task_id))
        if not raw:
            raise HTTPException(status_code=404, detail=f"Analysis task {task_id} not found")

        data = _decode_redis_hash(raw)
        status = data.get("status", "queued")
        symbol = data.get("symbol", "")
        result = None
        if status == "done" and symbol:
            ds_date = _parse_task_ds(data.get("ds"))
            if ds_date is not None:
                prompt_version = data.get("prompt_version", "").strip() or None
                df = self._store.get_analysis(
                    symbol,
                    ds_date,
                    prompt_version=prompt_version,
                )
                result = analysis_df_to_summary(df)

        return AnalysisTaskStatusResponse(
            task_id=data.get("task_id") or task_id,
            symbol=symbol,
            status=status,  # type: ignore[arg-type]
            result=result,
            error=data.get("error") or None,
            created_at=coerce_optional_datetime(data.get("created_at")),
            updated_at=coerce_optional_datetime(data.get("updated_at")),
        )
