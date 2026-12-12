"""Shared resilience primitives: async circuit breaker, tenacity retry, and fault injection.

Why: contains cascading failures across LLM, Pinecone, and MCP dependencies using
bounded retries with exponential backoff + jitter, fast-fail circuit breakers, and
prod-guarded fault-injection switches (`FAIL_LLM`, `FAIL_PINECONE`, `FAIL_MCP`) read
strictly from `Settings`.

Task: T14  (see docs/todo/T14-*.md)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Literal, TypeVar

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import CBError, LLMError, MCPError, VectorDBError
from cb_assistant.logging import get_logger

T = TypeVar("T")
FaultTarget = Literal["llm", "pinecone", "mcp"]

_logger = get_logger(__name__)


class BreakerState(StrEnum):
    """States of an `AsyncCircuitBreaker`."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class AsyncCircuitBreaker:
    """Async-safe circuit breaker (closed -> open -> half_open -> closed)."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        error_cls: type[CBError] = CBError,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._name = name
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_timeout = max(0.0, recovery_timeout_seconds)
        self._error_cls = error_cls
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failure_count = 0
        self._opened_at = 0.0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> BreakerState:
        """Current circuit breaker state (evaluating recovery timeout lazily)."""
        if (
            self._state == BreakerState.OPEN
            and (self._clock() - self._opened_at) >= self._recovery_timeout
        ):
            return BreakerState.HALF_OPEN
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        """Execute `fn` under circuit-breaker protection, failing fast when open."""
        async with self._lock:
            current = self.state
            if current == BreakerState.OPEN:
                _logger.warning("resilience.breaker_open", breaker=self._name)
                raise self._error_cls(
                    f"Circuit breaker '{self._name}' is open.",
                )
            if current == BreakerState.HALF_OPEN:
                self._state = BreakerState.HALF_OPEN

        try:
            result = await fn()
        except Exception:
            async with self._lock:
                self._failure_count += 1
                if (
                    self._state == BreakerState.HALF_OPEN
                    or self._failure_count >= self._failure_threshold
                ):
                    self._state = BreakerState.OPEN
                    self._opened_at = self._clock()
                    _logger.warning(
                        "resilience.breaker_tripped",
                        breaker=self._name,
                        failures=self._failure_count,
                    )
            raise
        else:
            async with self._lock:
                self._failure_count = 0
                self._state = BreakerState.CLOSED
            return result

    async def reset(self) -> None:
        """Reset breaker back to CLOSED state (primarily for tests)."""
        async with self._lock:
            self._failure_count = 0
            self._state = BreakerState.CLOSED
            self._opened_at = 0.0


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, CBError):
        return exc.retryable
    return isinstance(exc, TimeoutError)


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    initial_wait: float = 0.2,
    max_wait: float = 2.0,
    jitter: float = 0.2,
    should_retry: Callable[[BaseException], bool] = _is_retryable_error,
) -> T:
    """Execute an async callable with tenacity exponential backoff + jitter."""
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(max(1, attempts)),
        wait=wait_exponential_jitter(initial=initial_wait, max=max_wait, jitter=jitter),
        retry=retry_if_exception(should_retry),
        reraise=True,
    ):
        with attempt:
            return await fn()
    raise AssertionError("Unreachable: AsyncRetrying always returns or raises.")


def check_fault_injection(
    target: FaultTarget,
    *,
    settings: Settings | None = None,
) -> None:
    """Raise a domain error when a demo fault-injection flag is enabled (no-op in prod)."""
    cfg = settings
    if cfg is None:
        try:
            cfg = get_settings()
        except Exception:
            return

    if cfg.app_env == "prod":
        return

    if target == "llm" and cfg.fail_llm:
        _logger.warning("resilience.fault_injected", target="llm", app_env=cfg.app_env)
        raise LLMError(
            "Fault injection: FAIL_LLM=1 active.",
            user_message="I'm having trouble reasoning right now, please try again.",
        )
    if target == "pinecone" and cfg.fail_pinecone:
        _logger.warning("resilience.fault_injected", target="pinecone", app_env=cfg.app_env)
        raise VectorDBError(
            "Fault injection: FAIL_PINECONE=1 active.",
            user_message="Knowledge base search is temporarily unavailable. Please try again.",
        )
    if target == "mcp" and cfg.fail_mcp:
        _logger.warning("resilience.fault_injected", target="mcp", app_env=cfg.app_env)
        raise MCPError(
            "Fault injection: FAIL_MCP=1 active.",
            user_message="Live directory unavailable. Continuing with available knowledge.",
        )
