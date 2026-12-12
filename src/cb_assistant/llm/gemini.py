"""Gemini chat model factory with retries, pro-to-fast fallback, and `LLMError` wrapping.

Why: separate low-latency routing/batch models (`fast`) from higher-reasoning synthesis
models (`pro`), enforce deterministic temperature 0 by default, and isolate callers from
raw provider exceptions.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import CBError, LLMError
from cb_assistant.logging import get_logger
from cb_assistant.resilience import check_fault_injection

_logger = get_logger(__name__)

ModelKind = Literal["fast", "pro"]


def _build_gemini(
    model_name: str,
    *,
    settings: Settings,
    temperature: float,
    max_retries: int,
    retry_attempts: int,
    request_timeout: float | None = None,
) -> Runnable[Any, BaseMessage]:
    """Instantiate one `ChatGoogleGenerativeAI` with bounded timeout and retry logic."""
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        max_retries=max_retries,
        timeout=request_timeout,
    )
    if retry_attempts > 1:
        return llm.with_retry(stop_after_attempt=retry_attempts)
    return llm


def get_chat_model(
    kind: ModelKind = "fast",
    *,
    temperature: float = 0.0,
    settings: Settings | None = None,
    max_retries: int = 0,
    retry_attempts: int = 2,
    request_timeout: float = 15.0,
) -> Runnable[Any, BaseMessage]:
    """Return a configured Gemini chat runnable.

    - `kind="fast"`: uses `GEMINI_FAST_MODEL` with bounded retries.
    - `kind="pro"`: uses `GEMINI_PRO_MODEL` with a single bounded attempt (`request_timeout`)
      so quota/429 or slow responses fail over promptly to `fast` instead of exhausting
      the outer node timeout before fallback can run.
    - `temperature=0.0` by default for deterministic routing and structured outputs.
    """
    if kind not in ("fast", "pro"):
        raise ValueError(f"Unsupported model kind: {kind!r}. Expected 'fast' or 'pro'.")

    cfg = settings if settings is not None else get_settings()
    fast_model = _build_gemini(
        cfg.gemini_fast_model,
        settings=cfg,
        temperature=temperature,
        max_retries=max_retries,
        retry_attempts=retry_attempts,
        request_timeout=request_timeout,
    )
    if kind == "fast":
        return fast_model

    pro_model = _build_gemini(
        cfg.gemini_pro_model,
        settings=cfg,
        temperature=temperature,
        max_retries=0,
        retry_attempts=1,
        request_timeout=request_timeout,
    )
    return pro_model.with_fallbacks([fast_model])


async def ainvoke_chat(
    model: Runnable[Any, BaseMessage],
    input_data: Any,
    *,
    timeout_seconds: float | None = None,
) -> BaseMessage:
    """Invoke a chat runnable asynchronously, translating failures into `LLMError`.

    Why: keeps raw provider stack traces and credentials out of user-facing messages
    while preserving any `CBError` already raised.
    """
    try:
        check_fault_injection("llm")
        if timeout_seconds is not None:
            async with asyncio.timeout(timeout_seconds):
                return await model.ainvoke(input_data)
        return await model.ainvoke(input_data)
    except CBError:
        raise
    except TimeoutError as exc:
        _logger.warning("llm.invoke_timeout", timeout_seconds=timeout_seconds)
        raise LLMError(
            "LLM invocation timed out",
            user_message="The AI model took too long to respond. Please try again.",
        ) from exc
    except Exception as exc:
        _logger.warning("llm.invoke_failed", error_type=type(exc).__name__)
        raise LLMError(f"LLM invocation failed: {type(exc).__name__}") from exc
