"""Async per-user Token Bucket limiter with per-role configurable thresholds.

Why: protects Gemini/Pinecone quotas and API availability per authenticated user
while allowing short bursts and returning a deterministic `retry_after` plus a
UI-friendly rate-limit event payload.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import structlog
from pydantic import BaseModel, ConfigDict

from cb_assistant.config import RateLimitConfig, Settings, get_settings
from cb_assistant.domain import Principal, Role
from cb_assistant.errors import RateLimited

logger = structlog.get_logger(__name__)


class RateLimitEvent(BaseModel):
    """UI-friendly structured event emitted when a request is rate-limited."""

    model_config = ConfigDict(frozen=True)

    type: Literal["rate_limit"] = "rate_limit"
    code: str = "rate_limited"
    user_id: str
    role: Role
    retry_after: float
    limit: int
    refill_per_sec: float
    message: str


class RateLimitDecision(BaseModel):
    """Result of a single token-bucket check."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    retry_after: float
    remaining: float
    limit: int
    event: RateLimitEvent | None = None


@dataclass
class _UserBucket:
    tokens: float
    last_refill: float
    capacity: int
    refill_rate: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def build_role_limits(settings: Settings | None = None) -> dict[Role, RateLimitConfig]:
    """Build per-role `RateLimitConfig` thresholds from application settings."""
    cfg = settings or get_settings()
    return {
        Role.VIEWER: cfg.rate_limit_viewer,
        Role.ANALYST: cfg.rate_limit_analyst,
        Role.ADMIN: cfg.rate_limit_admin,
    }


def build_rate_limit_event(
    principal: Principal,
    *,
    retry_after: float,
    config: RateLimitConfig,
) -> RateLimitEvent:
    """Create a UI-friendly rate-limit event for HTTP 429 and SSE responses."""
    wait_seconds = max(1, math.ceil(retry_after))
    return RateLimitEvent(
        user_id=principal.user_id,
        role=principal.role,
        retry_after=round(retry_after, 3),
        limit=config.capacity,
        refill_per_sec=config.refill_per_sec,
        message=f"Rate limit reached. Please wait {wait_seconds}s before trying again.",
    )


class TokenBucketRateLimiter:
    """Async per-user token bucket rate limiter with monotonic clock and per-user locks."""

    def __init__(
        self,
        *,
        limits: dict[Role, RateLimitConfig] | None = None,
        settings: Settings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limits = limits if limits is not None else build_role_limits(settings)
        self._clock = clock
        self._buckets: dict[str, _UserBucket] = {}
        self._registry_lock = asyncio.Lock()

    def config_for(self, role: Role) -> RateLimitConfig:
        """Return the token-bucket configuration for `role`."""
        return self._limits[role]

    async def _get_or_create_bucket(self, principal: Principal) -> _UserBucket:
        config = self.config_for(principal.role)
        bucket = self._buckets.get(principal.user_id)
        if bucket is not None:
            return bucket

        async with self._registry_lock:
            bucket = self._buckets.get(principal.user_id)
            if bucket is None:
                bucket = _UserBucket(
                    tokens=float(config.capacity),
                    last_refill=self._clock(),
                    capacity=config.capacity,
                    refill_rate=config.refill_per_sec,
                )
                self._buckets[principal.user_id] = bucket
            return bucket

    async def check(self, principal: Principal, *, cost: float = 1.0) -> RateLimitDecision:
        """Attempt to consume `cost` tokens for `principal` and return a `RateLimitDecision`."""
        if cost <= 0:
            raise ValueError("Token cost must be positive.")

        config = self.config_for(principal.role)
        bucket = await self._get_or_create_bucket(principal)

        async with bucket.lock:
            now = self._clock()
            elapsed = max(0.0, now - bucket.last_refill)

            if bucket.capacity != config.capacity or bucket.refill_rate != config.refill_per_sec:
                bucket.capacity = config.capacity
                bucket.refill_rate = config.refill_per_sec
                bucket.tokens = min(bucket.tokens, float(bucket.capacity))

            bucket.tokens = min(
                float(bucket.capacity),
                bucket.tokens + elapsed * bucket.refill_rate,
            )
            bucket.last_refill = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return RateLimitDecision(
                    allowed=True,
                    retry_after=0.0,
                    remaining=bucket.tokens,
                    limit=bucket.capacity,
                )

            deficit = cost - bucket.tokens
            retry_after = deficit / bucket.refill_rate
            event = build_rate_limit_event(
                principal,
                retry_after=retry_after,
                config=config,
            )
            logger.warning(
                "rate_limit.exceeded",
                user_id=principal.user_id,
                role=principal.role.value,
                retry_after=event.retry_after,
                limit=bucket.capacity,
            )
            return RateLimitDecision(
                allowed=False,
                retry_after=retry_after,
                remaining=bucket.tokens,
                limit=bucket.capacity,
                event=event,
            )

    async def consume_or_raise(
        self,
        principal: Principal,
        *,
        cost: float = 1.0,
    ) -> RateLimitDecision:
        """Consume a token or raise `RateLimited` carrying `retry_after`."""
        decision = await self.check(principal, cost=cost)
        if not decision.allowed:
            raise RateLimited(
                retry_after=decision.retry_after,
                user_message=decision.event.message if decision.event else None,
            )
        return decision

    def reset(self, user_id: str | None = None) -> None:
        """Clear bucket state for a single user or all users."""
        if user_id is None:
            self._buckets.clear()
        else:
            self._buckets.pop(user_id, None)


_default_limiter: TokenBucketRateLimiter | None = None


def get_rate_limiter() -> TokenBucketRateLimiter:
    """Return the process-wide `TokenBucketRateLimiter` configured from settings."""
    global _default_limiter
    if _default_limiter is None:
        _default_limiter = TokenBucketRateLimiter()
    return _default_limiter


def reset_rate_limiter() -> None:
    """Reset the cached default rate limiter (for tests or settings reload)."""
    global _default_limiter
    _default_limiter = None
