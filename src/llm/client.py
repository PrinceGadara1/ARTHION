"""
src/llm/client.py

LLM client protocol, Google GenAI structured-output client, and offline
queue-backed FakeLLMClient for tests (Step 2.4-S6).
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

import config.settings as settings
from src.llm.validate import parse_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PLACEHOLDER_KEYS = {"", "your-key-here", "your_api_key_here"}
_DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "per day",
    "daily",
    "requestsperday",
    "tokensperday",
)
_RETRY_DELAY_RE = re.compile(
    r"(?:retry(?:\s+in|\s+after)|retryDelay['\":\s]+)\s*(\d+(?:\.\d+)?)\s*s?",
    re.IGNORECASE,
)


@dataclass
class LLMResult:
    """Normalized response returned by every LLMClient implementation."""

    data: dict[str, Any] | None = None
    raw_text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    latency_s: float = 0.0
    error: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by all structured-JSON LLM clients."""

    def complete_json(
        self,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any] | type[BaseModel],
        max_tokens: int = settings.LLM_MAX_OUTPUT_TOKENS,
    ) -> LLMResult: ...


def _flatten_error_text(err: Exception) -> str:
    parts = [str(err)]
    msg = getattr(err, "message", None)
    if msg:
        parts.append(str(msg))
    details = getattr(err, "details", None)
    if details is not None:
        try:
            parts.append(json.dumps(details, default=str))
        except Exception:
            parts.append(str(details))
    return " ".join(parts)


def _is_daily_quota_error(err: Exception) -> bool:
    haystack = _flatten_error_text(err).lower()
    return any(marker in haystack for marker in _DAILY_QUOTA_MARKERS)


def _find_retry_delay_value(obj: Any) -> float | None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if str(key).lower() in ("retrydelay", "retry_delay"):
                if isinstance(val, (int, float)):
                    return float(val)
                if isinstance(val, str):
                    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", val, re.IGNORECASE)
                    if m:
                        return float(m.group(1))
            found = _find_retry_delay_value(val)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_retry_delay_value(item)
            if found is not None:
                return found
    return None


def _extract_retry_delay_s(err: Exception, default: float = 10.0) -> float:
    details = getattr(err, "details", None)
    found = _find_retry_delay_value(details)
    if found is not None:
        return max(0.5, min(found, 120.0))

    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(0.5, min(float(retry_after), 120.0))
            except ValueError:
                pass

    match = _RETRY_DELAY_RE.search(_flatten_error_text(err))
    if match:
        return max(0.5, min(float(match.group(1)), 120.0))

    return default


def _extract_response_text(response: Any) -> str:
    try:
        text = response.text
        if isinstance(text, str) and text:
            return text
    except Exception:
        pass
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
        if chunks:
            return "".join(chunks)
    return ""


class GeminiClient:
    """Google GenAI structured-output client using google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (os.getenv("GEMINI_API_KEY", "").strip() or settings.GEMINI_API_KEY.strip())
        )
        self._api_key = resolved_key
        self.model = model or settings.LLM_MODEL
        raw_level = thinking_level if thinking_level is not None else settings.LLM_THINKING_LEVEL
        self.thinking_level = raw_level.strip()
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self._client = client
        self._sleep = sleep_fn

    def _has_usable_key(self) -> bool:
        return self._api_key.strip() not in _PLACEHOLDER_KEYS

    def _get_sdk_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
        return self._client

    def complete_json(
        self,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any] | type[BaseModel],
        max_tokens: int = settings.LLM_MAX_OUTPUT_TOKENS,
    ) -> LLMResult:
        """Call Gemini with structured JSON output; never raises, returns LLMResult."""
        t0 = time.monotonic()

        if self._client is None and not self._has_usable_key():
            logger.warning("GeminiClient called without a configured GEMINI_API_KEY")
            return LLMResult(
                model=self.model,
                latency_s=time.monotonic() - t0,
                error="missing_api_key",
            )

        schema_arg = copy.deepcopy(json_schema) if isinstance(json_schema, dict) else json_schema
        config_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": int(max_tokens),
            "response_mime_type": "application/json",
            "response_schema": schema_arg,
            "http_options": types.HttpOptions(timeout=int(self.timeout_s * 1000)),
        }
        if self.thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level.upper()
            )
        # Do NOT pass temperature, top_p, or top_k (unsupported/ignored on Gemini 3.5+).
        config = types.GenerateContentConfig(**config_kwargs)

        sdk_client = self._get_sdk_client()
        response: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                response = sdk_client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=config,
                )
                break
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code == 429:
                    if _is_daily_quota_error(exc):
                        logger.warning(
                            "Gemini daily quota exhausted (model=%s, schema=%s)",
                            self.model,
                            schema_name,
                        )
                        return LLMResult(
                            model=self.model,
                            latency_s=time.monotonic() - t0,
                            error="daily_quota",
                        )
                    if attempt < self.max_retries:
                        delay = _extract_retry_delay_s(exc)
                        logger.warning(
                            "Gemini 429 rate limit (model=%s, schema=%s); waiting %.1fs (attempt %d/%d)",
                            self.model,
                            schema_name,
                            delay,
                            attempt + 1,
                            self.max_retries + 1,
                        )
                        self._sleep(delay)
                        continue
                    return LLMResult(
                        model=self.model,
                        latency_s=time.monotonic() - t0,
                        error=f"rate_limited: {exc.status or '429'}",
                    )

                if code in (500, 502, 503, 504) and attempt < self.max_retries:
                    delay = 2.0 * (attempt + 1)
                    logger.warning(
                        "Gemini transient %s (model=%s, schema=%s); retrying in %.1fs (attempt %d/%d)",
                        code,
                        self.model,
                        schema_name,
                        delay,
                        attempt + 1,
                        self.max_retries + 1,
                    )
                    self._sleep(delay)
                    continue

                logger.warning(
                    "Gemini APIError (model=%s, schema=%s, code=%s)",
                    self.model,
                    schema_name,
                    code,
                )
                return LLMResult(
                    model=self.model,
                    latency_s=time.monotonic() - t0,
                    error=f"api_error_{code}: {exc.message or exc.status or type(exc).__name__}",
                )
            except Exception as exc:
                logger.warning(
                    "Gemini request failed (model=%s, schema=%s): %s",
                    self.model,
                    schema_name,
                    type(exc).__name__,
                )
                return LLMResult(
                    model=self.model,
                    latency_s=time.monotonic() - t0,
                    error=f"{type(exc).__name__}: {exc}",
                )

        elapsed = time.monotonic() - t0
        raw_text = _extract_response_text(response)
        usage = getattr(response, "usage_metadata", None)
        tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)

        try:
            data = parse_json(raw_text)
        except ValueError as exc:
            logger.warning(
                "Gemini response JSON parse failed (model=%s, schema=%s): %s",
                self.model,
                schema_name,
                exc,
            )
            return LLMResult(
                data=None,
                raw_text=raw_text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                model=self.model,
                latency_s=elapsed,
                error=f"json_parse_error: {exc}",
            )

        logger.info(
            "Gemini complete_json ok (model=%s, schema=%s, tokens_in=%d, tokens_out=%d, latency_s=%.3f)",
            self.model,
            schema_name,
            tokens_in,
            tokens_out,
            elapsed,
        )
        return LLMResult(
            data=data,
            raw_text=raw_text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=self.model,
            latency_s=elapsed,
            error=None,
        )


class FakeLLMClient:
    """Deterministic queue-backed LLMClient for offline unit tests."""

    def __init__(
        self,
        responses: Iterable[dict[str, Any] | str] = (),
        model: str = "fake-llm",
    ) -> None:
        self._queue: deque[dict[str, Any] | str] = deque(responses)
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any] | type[BaseModel],
        max_tokens: int = settings.LLM_MAX_OUTPUT_TOKENS,
    ) -> LLMResult:
        """Pop the next queued response and return an LLMResult without network I/O."""
        self.calls.append(
            {
                "system": system,
                "user": user,
                "schema_name": schema_name,
                "max_tokens": max_tokens,
            }
        )
        if not self._queue:
            return LLMResult(model=self.model, error="empty_fake_queue")

        item = self._queue.popleft()
        tokens_in = max(1, len(system + user) // 4)

        if isinstance(item, dict):
            raw_text = json.dumps(item)
            data: dict[str, Any] | None = dict(item)
            error: str | None = None
        elif isinstance(item, str):
            raw_text = item
            try:
                data = parse_json(raw_text)
                error = None
            except ValueError as exc:
                data = None
                error = f"json_parse_error: {exc}"
        else:
            raw_text = str(item)
            data = None
            error = f"unsupported_fake_response_type: {type(item).__name__}"

        tokens_out = max(1, len(raw_text) // 4) if raw_text else 0
        return LLMResult(
            data=data,
            raw_text=raw_text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=self.model,
            latency_s=0.001,
            error=error,
        )


def get_client(provider: str | None = None) -> LLMClient:
    """Instantiate the configured LLMClient based on settings.LLM_PROVIDER."""
    chosen = (provider if provider is not None else settings.LLM_PROVIDER).strip().lower()
    if chosen == "gemini":
        return GeminiClient()
    if chosen == "fake":
        return FakeLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER={chosen!r}; expected 'gemini' or 'fake'")


class _PingResponse(BaseModel):
    ok: bool
    reply: str


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="python -m src.llm.client",
        description="Smoke-test the configured LLM client.",
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="Send one tiny structured-JSON ping request (skipped if no API key).",
    )
    args = parser.parse_args()

    if args.ping:
        client = GeminiClient()
        if not client._has_usable_key():
            print("Skipping --ping: GEMINI_API_KEY is not configured.")
        else:
            res = client.complete_json(
                system="Respond only with valid JSON matching the schema.",
                user='Return {"ok": true, "reply": "pong"}.',
                schema_name="PingResponse",
                json_schema=_PingResponse,
                max_tokens=64,
            )
            print(
                f"model={res.model} tokens_in={res.tokens_in} tokens_out={res.tokens_out} "
                f"latency_s={res.latency_s:.3f} error={res.error} data={res.data}"
            )
